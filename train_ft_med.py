# -*- coding: utf-8 -*-
"""
用预处理好的 MALDI-TOF 质谱特征训练 FT-Transformer，做 MRSA vs MSSA 二分类。

本次加入了三项「稳健性」优化：
    1. 早停（early stopping）：训练集内部再切一小块 dev，监控 dev macro-F1，
       连续 patience 轮不涨就停，载回最优模型（不碰验证集，不偷看）。
    2. 岭回归线性基线：手写 ridge（闭式解），和 FT-Transformer 同场 PK。
       192 个样本 + 弱信号下，线性模型往往更好，有对照才站得住脚。
    3. K 折交叉验证 + 多 seed：每折、每个 seed 各跑一次，报告「均值 ± 标准差」。
       CV 压住「数据怎么切」的噪声，多 seed 压住「模型怎么初始化」的噪声。

用法：
    # 方式一：预切分 train/valid，多 seed 平均
    python train_ft_med.py --epochs 100 --seeds 3

    # 方式二：5 折交叉验证 × 3 seed（最稳健的估计）
    python train_ft_med.py --cv 5 --seeds 3 --epochs 100

输出：
    - 终端：FT-Transformer 和 岭回归基线 各自的 acc / macro-F1 / AUC（均值 ± 标准差）
    - plots/med_loss_curve.png（方式一：train vs valid 曲线）
    - plots/med_confusion_matrix.png（混淆矩阵热力图）
"""
import os, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from rtdl_revisiting_models import FTTransformer

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False
    plt = None

OUT = 'features'
PLOTS = 'plots'
LABELS = ['MSSA', 'MRSA']  # 0=MSSA(敏感), 1=MRSA(耐药)


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def binary_auc(y_true, y_score):
    """二分类 ROC-AUC（手写，不依赖 sklearn）。y_score 是正类(MRSA)的分数。"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score, kind='mergesort')
    y_true = y_true[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = np.arange(1, len(y_true) + 1)
    pos_ranks = ranks[y_true == 1]
    return float((pos_ranks.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion_matrix(y_true, y_pred):
    """2×2 混淆矩阵。行=真实(0=MSSA,1=MRSA)，列=预测。
    cm[0,0]=真阴性  cm[0,1]=假阳性  cm[1,0]=假阴性  cm[1,1]=真阳性"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_cm(cm):
    """从 2×2 混淆矩阵算出 acc / macro-F1 / 各类 P/R/F1。"""
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    prec0 = tn / (tn + fn + 1e-9)   # MSSA 的精确率
    rec0 = tn / (tn + fp + 1e-9)    # MSSA 的召回率
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0 + 1e-9)
    prec1 = tp / (tp + fp + 1e-9)   # MRSA 的精确率
    rec1 = tp / (tp + fn + 1e-9)    # MRSA 的召回率
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1 + 1e-9)
    macro_f1 = (f1_0 + f1_1) / 2
    return {'acc': acc, 'macro_f1': macro_f1,
            'prec0': prec0, 'rec0': rec0, 'f1_0': f1_0,
            'prec1': prec1, 'rec1': rec1, 'f1_1': f1_1}


def predict(model, x_cont, device, batch_size=64):
    """对 x_cont 做预测，返回 (预测标签, 正类MRSA概率)。质谱无类别特征 -> x_cat=None。"""
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(x_cont), batch_size):
            xb = x_cont[i:i + batch_size].to(device)
            out = model(xb, None)                # 关键：x_cat 传 None
            p = torch.softmax(out, dim=1)
            preds.append(p.argmax(1).cpu().numpy())
            probs.append(p[:, 1].cpu().numpy())  # 第 1 列 = MRSA 的概率
    return np.concatenate(preds), np.concatenate(probs)


def build_model(n_cont):
    """建一个「小号」FT-Transformer：1 层、小嵌入、高 dropout（样本少，防过拟合）。"""
    kw = FTTransformer.get_default_kwargs(n_blocks=1)  # 基础：1 层, d_block=96
    kw['d_block'] = 64            # 更小的嵌入维度
    kw['attention_dropout'] = 0.2
    kw['ffn_dropout'] = 0.2
    kw['residual_dropout'] = 0.1
    return FTTransformer(n_cont_features=n_cont, cat_cardinalities=[], d_out=2, **kw)


def stratified_split(y, val_frac, seed):
    """二分类分层切分，返回 (train_idx, val_idx)。保证两类比例一致。"""
    y = y.numpy()
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        nv = int(len(ci) * val_frac)
        va.append(ci[:nv]); tr.append(ci[nv:])
    return np.concatenate(tr), np.concatenate(va)


def stratified_kfold(y, k, seed):
    """按标签分层的 k 折切分。返回 [(train_idx, val_idx), ...]"""
    y = y.numpy()
    rng = np.random.RandomState(seed)
    per_class = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        per_class.append(np.array_split(idx, k))
    folds = []
    for i in range(k):
        va = np.concatenate([per_class[c][i] for c in range(len(per_class))])
        tr = np.concatenate([per_class[c][j] for c in range(len(per_class))
                             for j in range(k) if j != i])
        folds.append((tr, va))
    return folds


def ridge_baseline(x_tr, y_tr, x_va, y_va, lam=1.0):
    """岭回归线性基线（手写闭式解，不依赖 sklearn）。返回与 FT-Transformer 同格式的指标 dict。
    岭回归是判别力检测的「底线」：如果深度模型打不过它，说明深度模型在小数据上没必要。"""
    x_tr = x_tr.numpy().astype(np.float64)
    y_tr = y_tr.numpy().astype(np.float64)
    x_va = x_va.numpy().astype(np.float64)
    y_va = y_va.numpy().astype(np.float64)
    mu = x_tr.mean(0)
    xc = x_tr - mu
    yc = y_tr - y_tr.mean()
    A = xc.T @ xc + lam * np.eye(xc.shape[1])
    w = np.linalg.solve(A, xc.T @ yc)
    b = y_tr.mean() - w @ mu
    score = x_va @ w + b                    # 分数越高越像 MRSA
    y_pred = (score >= 0.5).astype(int)     # 0.5 阈值分类
    cm = confusion_matrix(y_va.astype(int), y_pred)
    m = metrics_from_cm(cm)
    m['auc'] = binary_auc(y_va, score)      # AUC 用连续分数，和阈值无关
    m['cm'] = cm
    m['y_true'] = y_va.astype(int)
    m['y_prob'] = score
    return m


def train_one_fold(x_tr, y_tr, x_va, y_va, args, seed=0):
    """训练一个 FT-Transformer（可早停），返回 (指标 dict, 历史 dict)。
    x_tr/y_tr: 训练集；x_va/y_va: 验证集（只用于最终打分 + 画曲线，不用于选模型）。"""
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(x_tr.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.make_parameter_groups(),
                                  lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()   # 数据 1:1 平衡，不需要类别权重

    # 早停：从训练集内部再切一小块 dev（20%），只用来选模型，绝不碰 x_va
    if args.patience > 0 and len(y_tr) >= 20:
        tr_idx, de_idx = stratified_split(y_tr, 0.2, seed)
        train_dl = DataLoader(TensorDataset(x_tr[tr_idx], y_tr[tr_idx]),
                              batch_size=args.batch_size, shuffle=True)
        dev_dl = DataLoader(TensorDataset(x_tr[de_idx], y_tr[de_idx]),
                            batch_size=args.batch_size)
    else:
        train_dl = DataLoader(TensorDataset(x_tr, y_tr),
                              batch_size=args.batch_size, shuffle=True)
        dev_dl = None

    va_dl = DataLoader(TensorDataset(x_va, y_va), batch_size=args.batch_size)
    hist = {'train_loss': [], 'train_acc': [], 'valid_loss': [], 'valid_acc': []}
    best_f1, best_state, bad = -1.0, None, 0

    for epoch in range(args.epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for (xb, yb) in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb, None)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            total += yb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            loss_sum += loss.item() * yb.size(0)
        hist['train_loss'].append(loss_sum / total)
        hist['train_acc'].append(correct / total)

        # 在 x_va 上算 loss/acc（只用于画 train vs valid 曲线，不用于选模型）
        model.eval()
        vl, vn, vc = 0.0, 0, 0
        with torch.no_grad():
            for (xb, yb) in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb, None)
                vl += loss_fn(out, yb).item() * yb.size(0)
                vn += yb.size(0)
                vc += (out.argmax(1) == yb).sum().item()
        hist['valid_loss'].append(vl / vn)
        hist['valid_acc'].append(vc / vn)

        # 早停：在 dev 上算 macro-F1，选最好的那轮
        if dev_dl is not None:
            dp, _ = predict(model, x_tr[de_idx], device, args.batch_size)
            dev_f1 = metrics_from_cm(confusion_matrix(y_tr[de_idx].numpy(), dp))['macro_f1']
            if dev_f1 > best_f1:
                best_f1, bad = dev_f1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break

        if (epoch + 1) % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            print(f'  epoch {epoch+1:3d}: train loss={hist["train_loss"][-1]:.4f} '
                  f'acc={hist["train_acc"][-1]:.4f} | valid loss={hist["valid_loss"][-1]:.4f} '
                  f'acc={hist["valid_acc"][-1]:.4f}')

    # 载回 dev 最优模型
    if best_state is not None:
        model.load_state_dict(best_state)

    # 最终在验证集 x_va 上打分
    y_pred, y_prob = predict(model, x_va, device, args.batch_size)
    cm = confusion_matrix(y_va.numpy(), y_pred)
    m = metrics_from_cm(cm)
    m['auc'] = binary_auc(y_va.numpy(), y_prob)
    m['cm'] = cm
    m['y_true'] = y_va.numpy()
    m['y_prob'] = y_prob
    return m, hist


def print_report(m, title=''):
    """打印完整指标。"""
    cm = m['cm']
    n = int(cm.sum())
    print(f'\n===== {title} (n={n}) =====')
    print(f'  acc={m["acc"]:.4f}  macro-F1={m["macro_f1"]:.4f}  AUC={m["auc"]:.4f}')
    print(f'  多数类基线(全猜一类): acc=0.5000  <-- 模型须高于此线')
    print('\n混淆矩阵 (行=真实, 列=预测):')
    print(f'{"":12s}{"预测MSSA":>12s}{"预测MRSA":>12s}')
    print(f'{"真实MSSA":12s}{cm[0, 0]:>12d}{cm[0, 1]:>12d}')
    print(f'{"真实MRSA":12s}{cm[1, 0]:>12d}{cm[1, 1]:>12d}')
    print('\n每类指标:')
    print(f'  MSSA(敏感): precision={m["prec0"]:.4f} recall={m["rec0"]:.4f} f1={m["f1_0"]:.4f}')
    print(f'  MRSA(耐药): precision={m["prec1"]:.4f} recall={m["rec1"]:.4f} f1={m["f1_1"]:.4f}')
    print(f'  (MRSA 召回率尤其重要：漏掉耐药菌=给病人用错药)')


def print_mean_std(name, accs, f1s, aucs):
    """打印一组多次运行结果的均值 ± 标准差。"""
    a = np.array(accs, dtype=float); f = np.array(f1s, dtype=float); u = np.array(aucs, dtype=float)
    print(f'\n===== {name}（{len(accs)} 次运行）=====')
    print(f'  acc       = {a.mean():.4f} ± {a.std():.4f}')
    print(f'  macro-F1  = {f.mean():.4f} ± {f.std():.4f}')
    print(f'  AUC       = {u.mean():.4f} ± {u.std():.4f}')


def plot_curves(hist, path):
    epochs = range(1, len(hist['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, hist['train_loss'], 'o-', label='train loss')
    ax1.plot(epochs, hist['valid_loss'], 's-', label='valid loss')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('loss'); ax1.legend(); ax1.set_title('Loss')
    ax2.plot(epochs, hist['train_acc'], 'o-', label='train acc')
    ax2.plot(epochs, hist['valid_acc'], 's-', label='valid acc')
    ax2.set_xlabel('epoch'); ax2.set_ylabel('accuracy'); ax2.legend(); ax2.set_title('Accuracy')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    thr = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thr else 'black')
    plt.colorbar(im); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def load(path):
    d = np.load(path, allow_pickle=True)
    return torch.tensor(d['x_cont'], dtype=torch.float32), torch.tensor(d['y'], dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--cv', type=int, default=0, help='N 折交叉验证(如 5)；0 表示用预切分的 train/valid')
    ap.add_argument('--seeds', type=int, default=3, help='每个切分跑几个不同随机种子，取平均')
    ap.add_argument('--patience', type=int, default=15, help='早停耐心；0 表示不早停、跑满 epochs')
    ap.add_argument('--lam', type=float, default=1.0, help='岭回归正则系数')
    ap.add_argument('--seed', type=int, default=42, help='基准随机种子（控制数据切分 + 各次运行种子）')
    args = ap.parse_args()

    os.makedirs(PLOTS, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}   基准 seed={args.seed}   早停耐心={args.patience}')

    # ================= 交叉验证模式 =================
    if args.cv > 0:
        full_path = os.path.join(OUT, 'med_data.npz')
        if not os.path.exists(full_path):
            print(f'错误：找不到 {full_path}，请先运行 preprocess_med.py'); return
        d = np.load(full_path, allow_pickle=True)
        x = torch.tensor(d['x_cont'], dtype=torch.float32)
        y = torch.tensor(d['y'], dtype=torch.long)
        print(f'全量 {len(y)} 个样本（MSSA {(y == 0).sum().item()}/MRSA {(y == 1).sum().item()}），'
              f'{args.cv} 折 × {args.seeds} seed')

        folds = stratified_kfold(y, args.cv, args.seed)

        # ---- FT-Transformer ----
        ft_accs, ft_f1s, ft_aucs = [], [], []
        total_cm = np.zeros((2, 2), dtype=int)
        all_true, all_prob = [], []
        for i, (tr_idx, va_idx) in enumerate(folds):
            fold_preds = []   # 本折内多个 seed 的预测概率，做平均（集成）
            for s in range(args.seeds):
                seed = args.seed + s * 1000 + i
                m, _ = train_one_fold(x[tr_idx], y[tr_idx], x[va_idx], y[va_idx], args, seed)
                ft_accs.append(m['acc']); ft_f1s.append(m['macro_f1']); ft_aucs.append(m['auc'])
                fold_preds.append(m['y_prob'])
            # 折内 seed 平均 -> 集成预测 -> 汇总混淆矩阵
            ens_score = np.mean(fold_preds, axis=0)
            ens_pred = (ens_score >= 0.5).astype(int)
            total_cm += confusion_matrix(y[va_idx].numpy(), ens_pred)
            all_true.append(y[va_idx].numpy()); all_prob.append(ens_score)
            print(f'  fold {i+1}/{args.cv}: 各 seed acc={np.mean(ft_accs[-args.seeds:]):.4f}')
        agg = metrics_from_cm(total_cm)
        agg['auc'] = binary_auc(np.concatenate(all_true), np.concatenate(all_prob))
        agg['cm'] = total_cm
        print_mean_std('FT-Transformer（CV 均值 ± 标准差）', ft_accs, ft_f1s, ft_aucs)
        print_report(agg, 'FT-Transformer 折内 seed 集成汇总')

        # ---- 岭回归基线（同样的 K 折） ----
        rg_accs, rg_f1s, rg_aucs = [], [], []
        rg_cm = np.zeros((2, 2), dtype=int)
        rg_true, rg_prob = [], []
        for i, (tr_idx, va_idx) in enumerate(folds):
            m = ridge_baseline(x[tr_idx], y[tr_idx], x[va_idx], y[va_idx], args.lam)
            rg_accs.append(m['acc']); rg_f1s.append(m['macro_f1']); rg_aucs.append(m['auc'])
            rg_cm += m['cm']; rg_true.append(m['y_true']); rg_prob.append(m['y_prob'])
        rg_agg = metrics_from_cm(rg_cm)
        rg_agg['auc'] = binary_auc(np.concatenate(rg_true), np.concatenate(rg_prob))
        rg_agg['cm'] = rg_cm
        print_mean_std('岭回归基线（CV 均值 ± 标准差）', rg_accs, rg_f1s, rg_aucs)
        print_report(rg_agg, '岭回归基线 汇总')

        if HAS_MPL:
            plot_cm(total_cm, os.path.join(PLOTS, 'med_confusion_matrix.png'))
            print(f'\n已保存混淆矩阵热力图到 {PLOTS}/med_confusion_matrix.png')
        return

    # ================= 默认：预切分 train/valid =================
    tr_path = os.path.join(OUT, 'med_train.npz')
    va_path = os.path.join(OUT, 'med_valid.npz')
    if not (os.path.exists(tr_path) and os.path.exists(va_path)):
        print(f'错误：找不到 {tr_path} / {va_path}，请先运行 preprocess_med.py'); return

    x_tr, y_tr = load(tr_path)
    x_va, y_va = load(va_path)
    n_feat, n_train = x_tr.shape[1], len(y_tr)
    print(f'连续特征 {n_feat} 列，训练样本 {n_train} 个，验证样本 {len(y_va)} 个')
    if n_feat > n_train:
        print(f'[警告] 特征数({n_feat}) > 训练样本数({n_train})，极易过拟合！')
        print(f'       建议先用更大分箱降维，例如: python preprocess_med.py --bin_width 200')

    # ---- FT-Transformer：多 seed ----
    print(f'\n--- FT-Transformer：{args.seeds} 个 seed ---')
    accs, f1s, aucs = [], [], []
    last_hist = None
    for s in range(args.seeds):
        seed = args.seed + s * 1000
        m, hist = train_one_fold(x_tr, y_tr, x_va, y_va, args, seed)
        accs.append(m['acc']); f1s.append(m['macro_f1']); aucs.append(m['auc'])
        last_hist = hist
        print(f'  seed {s+1}: acc={m["acc"]:.4f} macro-F1={m["macro_f1"]:.4f} AUC={m["auc"]:.4f}')
    print_mean_std('FT-Transformer（多 seed 均值 ± 标准差）', accs, f1s, aucs)
    if HAS_MPL and last_hist is not None:
        plot_curves(last_hist, os.path.join(PLOTS, 'med_loss_curve.png'))
        print(f'已保存 loss 曲线到 {PLOTS}/med_loss_curve.png')

    # ---- 岭回归基线 ----
    m_rg = ridge_baseline(x_tr, y_tr, x_va, y_va, args.lam)
    print_report(m_rg, '岭回归基线（预切分验证集）')

    if HAS_MPL:
        plot_cm(m_rg['cm'], os.path.join(PLOTS, 'med_confusion_matrix.png'))
        print(f'已保存混淆矩阵热力图到 {PLOTS}/med_confusion_matrix.png')


if __name__ == '__main__':
    main()
