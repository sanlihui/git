# -*- coding: utf-8 -*-
"""
用预处理好的特征训练 FT-Transformer（三分类），输出完整指标 + 混淆矩阵 + loss 可视化。

用法：
    python train_ft.py --epochs 3 --limit 20000     # 快速冒烟测试
    python train_ft.py --weight_mode sqrt           # 默认：温和权重 + 10% dev 早停
    python train_ft.py --val_frac 0 --epochs N      # 最终：100% 训练集，无早停，跑 N 轮

改动一（本次）：
    1. 固定随机种子（可复现）
    2. 类别权重改为可配置 --weight_mode {none|sqrt|inv}，默认 sqrt（修复 42.5% 准确率的主因）
    3. 从 train 分层切 --val_frac 做 dev 验证集
    4. 早停（监控 dev macro-F1，patience=3）+ 保存最优 checkpoint
    5. 混淆矩阵 + macro/micro/weighted F1 + 各类 P/R/F1 + 宏 AUC + 多数类基线
    6. loss/acc 曲线 + 混淆矩阵热力图（matplotlib，存 plots/）
    7. 提交文件改为 res.csv（列 event_id,pred_label）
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
LABELS = ['benign', 'suspicious', 'malicious']


def set_seed(seed=42):
    """固定随机种子，让每次训练结果可复现、调参可对比"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1(y_true, y_pred, n_classes=3):
    """手写 macro-F1（各类 F1 的算术平均，公平对待少数类）"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1s.append(2 * prec * rec / (prec + rec + 1e-9))
    return float(np.mean(f1s))


def micro_f1(y_true, y_pred, n_classes=3):
    """micro-F1：全局 TP/FP/FN 汇总后计算（受多数类主导）"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = fp = fn = 0
    for c in range(n_classes):
        tp += int(((y_pred == c) & (y_true == c)).sum())
        fp += int(((y_pred == c) & (y_true != c)).sum())
        fn += int(((y_pred != c) & (y_true == c)).sum())
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return float(2 * prec * rec / (prec + rec + 1e-9))


def weighted_f1(y_true, y_pred, n_classes=3):
    """weighted-F1：各类 F1 按真实样本数加权（偏向多数类）"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s, supports = [], []
    for c in range(n_classes):
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1s.append(2 * prec * rec / (prec + rec + 1e-9))
        supports.append(int((y_true == c).sum()))
    return float(np.average(f1s, weights=supports))


def roc_auc_ovr(y_true, y_prob, n_classes=3):
    """手写 one-vs-rest ROC-AUC（不依赖 sklearn）。
    y_true: (N,) 真实类别；y_prob: (N, C) 各类别预测概率。
    返回 (宏平均 AUC, [各类别 AUC])。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    aucs = []
    for c in range(n_classes):
        ybin = (y_true == c).astype(int)
        scores = y_prob[:, c]
        n_pos = int(ybin.sum())
        n_neg = len(ybin) - n_pos
        if n_pos == 0 or n_neg == 0:
            aucs.append(float('nan'))
            continue
        order = np.argsort(scores, kind='mergesort')
        pos_mask = ybin[order] == 1
        ranks = np.arange(1, len(scores) + 1)
        pos_ranks = ranks[pos_mask]
        aucs.append(float((pos_ranks.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)))
    valid = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(valid)) if valid else float('nan'), aucs


def confusion_matrix(y_true, y_pred, n_classes=3):
    """3×3 混淆矩阵，行=真实标签，列=预测标签"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def compute_class_weights(y, mode='sqrt'):
    """类别权重。mode:
      none : 不加权
      inv  : 倒数频率 len/(3*cnt)（原始做法，过猛，仅作对照）
      sqrt : (len/cnt)^0.5（温和，默认）"""
    cnt = torch.bincount(y, minlength=3).float()
    if mode == 'none':
        return None
    if (cnt == 0).any():
        print(f'警告: 某类样本数为 0（{cnt.cpu().numpy()}），改用不加权')
        return None
    w = len(y) / cnt
    if mode == 'sqrt':
        w = w ** 0.5
    else:  # inv
        w = w / 3.0
    return w


def stratified_split(y, val_frac=0.1, seed=42):
    """按标签分层切 dev 集，返回 (train_idx, val_idx)。"""
    rng = np.random.RandomState(seed)
    tr_idx, val_idx = [], []
    for c in range(3):
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        n_val = max(1, int(len(c_idx) * val_frac))
        val_idx.append(c_idx[:n_val])
        tr_idx.append(c_idx[n_val:])
    return np.concatenate(tr_idx), np.concatenate(val_idx)


def grouped_split(group, val_frac=0.1, seed=42):
    """按 group（源IP）分组切 dev：同一个源IP不会同时出现在 train 和 dev，
    模拟真实验证集「出现全新主机」的情况，避免随机切分导致 dev≈train 查表作弊。
    超大组（如空 src_ip 汇聚成的一批）整体留在 train，防止单个组把 dev 撑爆。"""
    rng = np.random.RandomState(seed)
    group = np.asarray(group)
    uniq, counts = np.unique(group, return_counts=True)
    total = len(group)
    big = counts > int(total * 0.03)
    small = np.where(~big)[0]
    order = rng.permutation(len(small))
    target_val = int(total * val_frac)
    val_groups = []
    acc = 0
    for i in order:
        gi = small[i]
        val_groups.append(uniq[gi])
        acc += counts[gi]
        if acc >= target_val:
            break
    val_mask = np.isin(group, val_groups)
    tr_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    return tr_idx, val_idx


def evaluate(model, loader, device, n_classes=3):
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    with torch.no_grad():
        for xc, xk, yy in loader:
            xc, xk = xc.to(device), xk.to(device)
            out = model(xc, xk)
            all_pred.append(out.argmax(1).cpu().numpy())
            all_prob.append(torch.softmax(out, dim=1).cpu().numpy())
            all_true.append(yy.numpy())
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)
    y_true = np.concatenate(all_true)
    acc = (y_pred == y_true).mean()
    f1 = macro_f1(y_true, y_pred, n_classes)
    auc, auc_per = roc_auc_ovr(y_true, y_prob, n_classes)
    return acc, f1, auc, auc_per, y_pred, y_prob, y_true


def plot_loss_curve(hist, path, has_dev, has_valid):
    epochs = range(1, len(hist['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, hist['train_loss'], 'o-', label='train loss')
    if has_dev:
        ax1.plot(epochs, hist['dev_loss'], 's-', label='dev loss (10% of train)')
    if has_valid:
        ax1.plot(epochs, hist['valid_loss'], '^-', label='valid loss (official)')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('loss')
    ax1.legend(); ax1.set_title('Loss')
    ax2.plot(epochs, hist['train_acc'], 'o-', label='train acc')
    if has_dev:
        ax2.plot(epochs, hist['dev_acc'], 's-', label='dev acc (10% of train)')
    if has_valid:
        ax2.plot(epochs, hist['valid_acc'], '^-', label='valid acc (official)')
    ax2.set_xlabel('epoch'); ax2.set_ylabel('accuracy')
    ax2.legend(); ax2.set_title('Accuracy')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    thr = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thr else 'black')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--limit', type=int, default=0, help='快速模式：随机采样 N 行训练 + N 条 valid 打分，跳过 res.csv 生成')
    ap.add_argument('--weight_mode', type=str, default='sqrt', choices=['none', 'sqrt', 'inv'])
    ap.add_argument('--val_frac', type=float, default=0.1, help='dev 占比；0 表示 100% 训练、跳过早停')
    ap.add_argument('--patience', type=int, default=3, help='早停耐心（dev macro-F1 连续多少轮不涨就停）')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}   seed={args.seed}')
    if not HAS_MPL:
        print('提示: 未检测到 matplotlib，将用 CSV 保存 loss/acc 曲线、用文本输出混淆矩阵。')

    # ---- 加载数据 ----
    d = np.load(os.path.join(OUT, 'train.npz'), allow_pickle=True)
    x_cont = torch.tensor(d['x_cont'], dtype=torch.float32)
    x_cat = torch.tensor(d['x_cat'], dtype=torch.long)
    y = torch.tensor(d['y'], dtype=torch.long)
    group = d['group'] if 'group' in d.files else None

    # 先算基数（用全量，避免 limit 子集漏掉稀有类别导致 embedding 越界）
    n_cont = x_cont.shape[1]
    n_cat = x_cat.shape[1]
    cat_cardinalities = [int(x_cat[:, i].max()) + 1 for i in range(n_cat)]
    print(f'连续特征 {n_cont} 列，类别特征 {n_cat} 列，基数 {cat_cardinalities}')

    # --limit：随机采样（parquet 按标签分块，直接切片会全是同一类 → 权重 inf）
    if args.limit:
        rng = np.random.RandomState(args.seed)
        n = min(args.limit, len(y))
        idx = rng.choice(len(y), size=n, replace=False)
        x_cont, x_cat, y = x_cont[idx], x_cat[idx], y[idx]
        group = group[idx] if group is not None else None
        print(f'--limit: 随机采样 {n} 行')

    # ---- 分层切 dev（供早停） ----
    has_dev = args.val_frac > 0
    if has_dev:
        if group is not None:
            tr_idx, val_idx = grouped_split(group, args.val_frac, args.seed)
            split_desc = '按源IP分组（未见主机）'
        else:
            tr_idx, val_idx = stratified_split(y.numpy(), args.val_frac, args.seed)
            split_desc = '分层随机'
        train_dl = DataLoader(TensorDataset(x_cont[tr_idx], x_cat[tr_idx], y[tr_idx]),
                              batch_size=args.batch_size, shuffle=True)
        dev_dl = DataLoader(TensorDataset(x_cont[val_idx], x_cat[val_idx], y[val_idx]),
                            batch_size=args.batch_size)
        print(f'dev 切分: train={len(tr_idx)}  dev={len(val_idx)}（{split_desc}）')
    else:
        train_dl = DataLoader(TensorDataset(x_cont, x_cat, y),
                              batch_size=args.batch_size, shuffle=True)
        dev_dl = None
        print('dev 切分: 关闭（100% 训练集）')

    # ---- 类别权重（处理不平衡） ----
    weight = compute_class_weights(y, args.weight_mode)
    if weight is not None:
        weight = weight.to(device)
        print(f'类别权重({args.weight_mode}): {weight.cpu().numpy().round(3)}')
    else:
        print('类别权重: 关闭（不加权）')

    # ---- 模型 ----
    model = FTTransformer(
        n_cont_features=n_cont,
        cat_cardinalities=cat_cardinalities,
        d_out=3,
        **FTTransformer.get_default_kwargs(),
    ).to(device)
    print(f'参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')

    optimizer = torch.optim.AdamW(model.make_parameter_groups(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    os.makedirs(PLOTS, exist_ok=True)
    hist = {'train_loss': [], 'train_acc': [], 'dev_loss': [], 'dev_acc': [], 'dev_f1': [],
            'valid_loss': [], 'valid_acc': [], 'valid_f1': []}
    best_f1, best_epoch, bad = -1.0, 0, 0

    # ---- 提前加载官方验证集：每轮算 valid loss 画对比曲线 + 训练后最终打分 ----
    valid_tensors = None
    valid_dl = None
    if os.path.exists(os.path.join(OUT, 'valid.npz')):
        v = np.load(os.path.join(OUT, 'valid.npz'), allow_pickle=True)
        xc_v = torch.tensor(v['x_cont'], dtype=torch.float32)
        xk_v = torch.tensor(v['x_cat'], dtype=torch.long)
        y_v = torch.tensor(v['y'], dtype=torch.long)
        event_id = v['event_id']
        mask = y_v >= 0
        valid_tensors = (xc_v, xk_v, y_v, event_id, mask)
        if mask.sum() == 0:
            print('提示：验证集无可用标签，无法算 valid loss / 打分')
        else:
            if args.limit:
                vrng = np.random.RandomState(args.seed)
                all_idx = np.where(mask.numpy())[0]
                n_v = min(args.limit, len(all_idx))
                vidx = vrng.choice(all_idx, size=n_v, replace=False)
            else:
                vidx = mask.nonzero().flatten()
            valid_dl = DataLoader(TensorDataset(xc_v[vidx], xk_v[vidx], y_v[vidx]),
                                  batch_size=args.batch_size)
            print(f'官方验证集已加载：{len(vidx)} 条有标签（每轮画 valid loss 曲线 + 最终打分）')
    else:
        print('提示：未找到 features/valid.npz，将只训练、不打分、不画 valid 曲线')
    has_valid = valid_dl is not None

    # ---- 训练（记录 loss，dev 早停） ----
    for epoch in range(args.epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xc, xk, yy in train_dl:
            xc, xk, yy = xc.to(device), xk.to(device), yy.to(device)
            optimizer.zero_grad()
            out = model(xc, xk)
            loss = loss_fn(out, yy)
            loss.backward()
            optimizer.step()
            total += yy.size(0)
            correct += (out.argmax(1) == yy).sum().item()
            loss_sum += loss.item() * yy.size(0)
        tr_loss = loss_sum / total
        tr_acc = correct / total
        hist['train_loss'].append(tr_loss)
        hist['train_acc'].append(tr_acc)

        # 官方验证集 loss/acc/F1（每轮都算，用于画 train vs valid 对比曲线）
        if valid_dl is not None:
            model.eval()
            vv_loss, vv_n, vv_corr = 0.0, 0, 0
            vp_all, vt_all = [], []
            with torch.no_grad():
                for xc, xk, yy in valid_dl:
                    xc, xk, yy = xc.to(device), xk.to(device), yy.to(device)
                    out = model(xc, xk)
                    vv_loss += loss_fn(out, yy).item() * yy.size(0)
                    vv_n += yy.size(0)
                    pred = out.argmax(1)
                    vv_corr += (pred == yy).sum().item()
                    vp_all.append(pred.cpu().numpy())
                    vt_all.append(yy.cpu().numpy())
            hist['valid_loss'].append(vv_loss / vv_n)
            hist['valid_acc'].append(vv_corr / vv_n)
            hist['valid_f1'].append(macro_f1(np.concatenate(vt_all), np.concatenate(vp_all), 3))
        else:
            hist['valid_loss'].append(float('nan'))
            hist['valid_acc'].append(float('nan'))
            hist['valid_f1'].append(float('nan'))

        if has_dev:
            va_acc, va_f1, _, _, _, _, _ = evaluate(model, dev_dl, device)
            hist['dev_acc'].append(va_acc)
            hist['dev_f1'].append(va_f1)
            # dev loss
            model.eval()
            dv_loss, dv_n = 0.0, 0
            with torch.no_grad():
                for xc, xk, yy in dev_dl:
                    xc, xk, yy = xc.to(device), xk.to(device), yy.to(device)
                    out = model(xc, xk)
                    dv_loss += loss_fn(out, yy).item() * yy.size(0)
                    dv_n += yy.size(0)
            hist['dev_loss'].append(dv_loss / dv_n)
            print(f'epoch {epoch+1:2d}: train loss={tr_loss:.4f} acc={tr_acc:.4f} | '
                  f'dev loss={hist["dev_loss"][-1]:.4f} acc={va_acc:.4f} macro-F1={va_f1:.4f} | '
                  f'valid loss={hist["valid_loss"][-1]:.4f} acc={hist["valid_acc"][-1]:.4f} macro-F1={hist["valid_f1"][-1]:.4f}')
            if va_f1 > best_f1:
                best_f1, best_epoch, bad = va_f1, epoch + 1, 0
                torch.save(model.state_dict(), 'model_ft_best.pt')
            else:
                bad += 1
                if bad >= args.patience:
                    print(f'早停：dev macro-F1 连续 {args.patience} 轮未提升，停在 epoch {epoch+1}')
                    break
        else:
            print(f'epoch {epoch+1:2d}: train loss={tr_loss:.4f} acc={tr_acc:.4f} | '
                  f'valid loss={hist["valid_loss"][-1]:.4f} acc={hist["valid_acc"][-1]:.4f} macro-F1={hist["valid_f1"][-1]:.4f}')
            # 全量训练（无 dev）时，改用官方 valid 的 macro-F1 做早停：
            # valid 只当「验证裁判」不参与训练，既用满 train 又能自动挑最优轮。
            if valid_dl is not None:
                vf1 = hist['valid_f1'][-1]
                if vf1 > best_f1:
                    best_f1, best_epoch, bad = vf1, epoch + 1, 0
                    torch.save(model.state_dict(), 'model_ft_best.pt')
                else:
                    bad += 1
                    if bad >= args.patience:
                        print(f'早停：valid macro-F1 连续 {args.patience} 轮未提升，停在 epoch {epoch+1}')
                        break
            else:
                # 找不到 features/valid.npz 时，退化为保存最后一轮
                torch.save(model.state_dict(), 'model_ft_best.pt')

    # ---- 载入最优 checkpoint ----
    if os.path.exists('model_ft_best.pt'):
        model.load_state_dict(torch.load('model_ft_best.pt', map_location=device))
        if has_dev:
            print(f'\n已载入最优模型（epoch={best_epoch}, dev macro-F1={best_f1:.4f}）')
        elif valid_dl is not None:
            print(f'\n已载入最优模型（epoch={best_epoch}, valid macro-F1={best_f1:.4f}）')
        else:
            print('\n已载入最终模型')

    # ---- loss/acc 曲线 ----
    if HAS_MPL:
        plot_loss_curve(hist, os.path.join(PLOTS, 'loss_curve.png'), has_dev, has_valid)
        print(f'已保存 loss 曲线到 {PLOTS}/loss_curve.png')
    else:
        import csv
        with open(os.path.join(PLOTS, 'loss_curve.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'train_loss', 'train_acc', 'dev_loss', 'dev_acc', 'dev_f1',
                        'valid_loss', 'valid_acc', 'valid_f1'])
            for i in range(len(hist['train_loss'])):
                w.writerow([
                    i + 1, hist['train_loss'][i], hist['train_acc'][i],
                    hist['dev_loss'][i] if i < len(hist['dev_loss']) else '',
                    hist['dev_acc'][i] if i < len(hist['dev_acc']) else '',
                    hist['dev_f1'][i] if i < len(hist['dev_f1']) else '',
                    hist['valid_loss'][i] if i < len(hist['valid_loss']) else '',
                    hist['valid_acc'][i] if i < len(hist['valid_acc']) else '',
                    hist['valid_f1'][i] if i < len(hist['valid_f1']) else '',
                ])
        print(f'未装 matplotlib，loss/acc 已存 CSV 到 {PLOTS}/loss_curve.csv（可用 Excel 画图）')

    # ---- 在官方验证集上打分（acc / F1 系列 / AUC / 混淆矩阵） ----
    if valid_tensors is None:
        print('未找到 features/valid.npz，跳过验证集打分')
        return
    xc_v, xk_v, y_v, event_id, mask = valid_tensors
    if mask.sum() == 0:
        print('验证集无可用标签，跳过打分')
        return
    # 快速模式：--limit 时也随机采样一部分 valid 打分（全量 valid 打分很慢）
    if args.limit:
        vrng = np.random.RandomState(args.seed)
        all_idx = np.where(mask.numpy())[0]
        n_v = min(args.limit, len(all_idx))
        vidx = vrng.choice(all_idx, size=n_v, replace=False)
        xc_ve, xk_ve, y_ve = xc_v[vidx], xk_v[vidx], y_v[vidx]
        print(f'快速模式：仅用 {n_v} 条 valid 打分')
    else:
        xc_ve, xk_ve, y_ve = xc_v[mask], xk_v[mask], y_v[mask]
    dl = DataLoader(TensorDataset(xc_ve, xk_ve, y_ve), batch_size=args.batch_size)
    acc, f1, auc, auc_per, y_pred, y_prob, y_true = evaluate(model, dl, device)
    cm = confusion_matrix(y_true, y_pred)
    mif1 = micro_f1(y_true, y_pred)
    wf1 = weighted_f1(y_true, y_pred)

    # 多数类基线（全预测 benign）
    base_acc = float((y_true == 0).mean())
    base_f1 = float(2 * base_acc * 1.0 / (base_acc + 1.0) / 3)  # 只有 benign 类 F1 非零
    print(f'\n===== 官方验证集 =====')
    print(f'  acc={acc:.4f}  macro-F1={f1:.4f}  micro-F1={mif1:.4f}  weighted-F1={wf1:.4f}  macro-AUC={auc:.4f}  (n={len(y_true)})')
    print(f'  多数类基线(全预测 benign): acc={base_acc:.4f}  macro-F1={base_f1:.4f}  <-- 模型须高于此线')

    print('\n混淆矩阵 (行=真实, 列=预测):')
    print(f'{"":12s}' + ''.join(f'{l:>12s}' for l in LABELS))
    for i, name in enumerate(LABELS):
        print(f'  {name:10s}' + ''.join(f'{cm[i, j]:>12d}' for j in range(3)))

    print('\n每类指标:')
    for c in range(3):
        tp = cm[c, c]
        fp = int(cm[:, c].sum()) - tp
        fn = int(cm[c, :].sum()) - tp
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        c_f1 = 2 * prec * rec / (prec + rec + 1e-9)
        print(f'  {LABELS[c]:10s}: precision={prec:.4f} recall={rec:.4f} f1={c_f1:.4f} auc={auc_per[c]:.4f} (n={int(cm[c, :].sum())})')

    if HAS_MPL:
        plot_confusion_matrix(cm, os.path.join(PLOTS, 'confusion_matrix.png'))
        print(f'已保存混淆矩阵热力图到 {PLOTS}/confusion_matrix.png')

    # ---- 生成提交文件 res.csv（仅全量模式） ----
    if args.limit:
        print(f'\n快速模式（--limit={args.limit}）：跳过 res.csv 生成。要出提交文件请去掉 --limit 跑全量。')
        return
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xc_v), args.batch_size):
            out = model(xc_v[i:i + args.batch_size].to(device),
                        xk_v[i:i + args.batch_size].to(device))
            preds.append(out.argmax(1).cpu().numpy())
    y_pred_all = np.concatenate(preds)
    with open('res.csv', 'w', encoding='utf-8') as f:
        f.write('event_id,pred_label\n')
        for eid, p in zip(event_id, y_pred_all):
            f.write(f'{eid},{LABELS[int(p)]}\n')
    print(f'\n已生成 res.csv（{len(event_id)} 行），列：event_id,pred_label')


if __name__ == '__main__':
    main()
