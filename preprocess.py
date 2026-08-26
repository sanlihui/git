# -*- coding: utf-8 -*-
"""
SOC 日志数据预处理：原始 parquet -> FT-Transformer 需要的 x_cont / x_cat / y

用法：
    python preprocess.py --limit 20000    # 小样本快速冒烟测试
    python preprocess.py                  # 全量处理 train + valid

输出到 features/ 目录：
    train.npz   x_cont, x_cat, y, timestamp, event_id
    valid.npz   x_cont, x_cat, y(-1 表示无答案), timestamp, event_id
    refs.json   类别编码表 / 标签映射（用于核对）
"""
import os, json, argparse
import numpy as np
import pandas as pd

BASE = 'data'
OUT = 'features'
MISSING = 'MISSING'

# 5 列低基数类别，直接当 categorical
# 注：dst_host / src_host 已移除——它们在 train 内几乎一对一决定标签（泄漏），
# 且 valid 上 100% 为 MISSING，等于把答案明牌给了模型，去掉后才能逼模型学正文语义。
CAT_COLS = ['pipeline', 'vendor_name', 'product_name']

# 三分类标签
LABEL_MAP = {'benign': 0, 'suspicious': 1, 'malicious': 2}

# 日志正文里的关键词（脱敏后保留的动作/类型词，是最重要的信号）
KEYWORDS = [
    'deny', 'denied', 'blocked', 'drop', 'reject',
    'accept', 'permit', 'allow',
    'failed', 'failure', 'login', 'logon', 'password', 'authentication',
    'ssh', 'sudo', 'root', 'admin',
    'powershell', 'cmd', 'shell',
    'flows', 'original address', 'scan', 'attack',
    'error', 'warning', 'alert',
]

# 常见端口
COMMON_PORTS = {22, 53, 80, 443, 445, 3389, 8080, 123, 25, 21, 143, 993, 995, 161, 389, 636}


def load(path, limit):
    df = pd.read_parquet(path)
    if limit:
        # 注意：parquet 行是按标签分块的（head 会全是一个类），所以用随机采样
        df = df.sample(n=min(limit, len(df)), random_state=42).reset_index(drop=True)
    return df


def clean_cat(s):
    """空字符串 '' 和 NaN 统一成 MISSING"""
    s = s.fillna('')
    s = s.mask(s == '', MISSING)
    return s


def ip_feats(s, name):
    """IP -> 是否内网/回环/链路本地/全零/是不是合法 IP"""
    s = s.fillna('').astype(str)
    return pd.DataFrame({
        f'{name}_private':    s.str.contains(r'^(?:10\.|192\.168\.|172\.(?:1[6-9]|2[0-9]|3[0-1])\.|100\.(?:6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\.)', regex=True).astype(np.float32),
        f'{name}_loopback':   s.str.contains(r'^127\.', regex=True).astype(np.float32),
        f'{name}_linklocal':  s.str.contains(r'^169\.254\.', regex=True).astype(np.float32),
        f'{name}_zero':       (s == '0.0.0.0').astype(np.float32),
        f'{name}_is_ip':      s.str.match(r'^\d{1,3}(\.\d{1,3}){3}$').astype(np.float32),
    })


def port_feats(s):
    """src_port(字符串) -> 数值端口 + 是否常见端口 + 是否高位端口"""
    port = pd.to_numeric(s, errors='coerce')
    return pd.DataFrame({
        'src_port_value':   port.fillna(-1).astype(np.float32),
        'src_port_common':  port.isin(COMMON_PORTS).astype(np.float32),
        'src_port_high':    (port > 1024).astype(np.float32),
        'src_port_missing': port.isna().astype(np.float32),
    })


def msg_feats(s):
    """日志正文 -> 长度/数字占比/特殊字符/词数 + 关键词标志"""
    s = s.fillna('').astype(str)
    L = s.str.len().astype(np.float32)
    d = {
        'msg_len':         L,
        'msg_digit_ratio': (s.str.count(r'\d') / (L + 1)).astype(np.float32),
        'msg_special':     s.str.count(r'[^a-zA-Z0-9\s]').astype(np.float32),
        'msg_words':       (s.str.count(r'\s+') + 1).astype(np.float32),
    }
    for kw in KEYWORDS:
        d['msg_kw_' + kw.replace(' ', '_')] = s.str.contains(kw, case=False, regex=False).astype(np.float32)
    return pd.DataFrame(d)


def time_feats(ts):
    """时间戳 -> 小时/星期几/是否周末 + 小时的周期编码"""
    dt = pd.to_datetime(ts, unit='s')
    h = dt.dt.hour
    return pd.DataFrame({
        'hour':        h.astype(np.float32),
        'dow':         dt.dt.dayofweek.astype(np.float32),
        'is_weekend':  (dt.dt.dayofweek >= 5).astype(np.float32),
        'hour_sin':    np.sin(2 * np.pi * h / 24).astype(np.float32),
        'hour_cos':    np.cos(2 * np.pi * h / 24).astype(np.float32),
    })


def build_features(df, refs=None):
    """把一行日志提炼成 (连续特征 X, 类别特征 Xcat)。
    refs=None 表示训练集：顺便学习编码表/频率表/标准化参数；
    传入 refs 表示验证集：复用训练集学到的表。"""
    is_train = refs is None
    if is_train:
        refs = {}

    # ---- 连续特征 ----
    parts = [
        time_feats(df['timestamp']),
        ip_feats(df['src_ip'], 'src_ip'),
        ip_feats(df['dst_ip'], 'dst_ip'),
        port_feats(df['src_port']),
        msg_feats(df['message_sanitized']),
    ]
    u = df['username'].fillna('')
    parts.append(pd.DataFrame({
        'username_missing': (u == '').astype(np.float32),
        'username_len':     u.str.len().astype(np.float32),
    }))
    X = pd.concat(parts, axis=1)

    # 计数类特征做 log1p 压缩量级。
    # 已移除按标识符(src_ip/username)统计的频率特征：它们在 valid 上标识符几乎不可见，
    # 会被填 0 再被标准化成极偏值，是 train/valid 漂移最大的来源。
    for c in ['msg_len', 'msg_special', 'msg_words']:
        X[c] = np.log1p(X[c])

    # ---- 标准化（用训练集 mean/std）----
    if is_train:
        refs['mean'] = X.mean().to_dict()
        refs['std'] = X.std().to_dict()
    mean_s = pd.Series(refs['mean'])
    std_s = pd.Series(refs['std']).replace(0, 1.0)
    X = (X - mean_s) / std_s

    # ---- 类别特征 ----
    if is_train:
        refs['cat_maps'] = {}
        for c in CAT_COLS:
            vals = sorted(set(clean_cat(df[c]).unique().tolist()) | {MISSING})
            refs['cat_maps'][c] = {v: i for i, v in enumerate(vals)}
    cat_parts = []
    for c in CAT_COLS:
        cmap = refs['cat_maps'][c]
        codes = clean_cat(df[c]).map(cmap).fillna(cmap[MISSING]).astype(np.int64)
        cat_parts.append(codes)
    Xcat = pd.concat(cat_parts, axis=1)

    return X.astype(np.float32), Xcat, refs


def encode_label(s):
    y = s.map(LABEL_MAP)
    if y.isna().any():
        print(f'    警告：有 {int(y.isna().sum())} 条未知标签，已置为 -1')
        y = y.fillna(-1)
    return y.astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 行（快速测试用）')
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    print('>>> 读取 train.parquet ...')
    train = load(os.path.join(BASE, 'train.parquet'), args.limit)
    print('>>> 构建 train 特征（同时学习编码表）...')
    Xtr, Xcat_tr, refs = build_features(train, None)
    y_tr = encode_label(train['label_binary'])
    print(f'    训练集标签分布：{pd.Series(y_tr).value_counts().to_dict()}')

    print('>>> 读取 valid_input.parquet ...')
    valid = load(os.path.join(BASE, 'valid_input.parquet'), args.limit)
    print('>>> 构建 valid 特征（复用 train 的编码表）...')
    Xva, Xcat_va, _ = build_features(valid, refs)

    # 答案按 event_id 对齐到 valid 的行顺序
    ans_path = os.path.join(BASE, 'valid_answer_private.parquet')
    if os.path.exists(ans_path):
        ans = load(ans_path, args.limit)
        m = ans.set_index('event_id')['label_binary']
        y_va = encode_label(valid['event_id'].map(m))
    else:
        y_va = pd.Series(np.full(len(valid), -1, dtype=np.int64))

    print('>>> 保存特征 ...')
    # 供 train_ft.py 做「按源IP分组」的诚实 dev 切分（模拟验证集出现全新主机）
    train_group = pd.factorize(train['src_ip'].fillna(''))[0].astype(np.int64)
    valid_group = pd.factorize(valid['src_ip'].fillna(''))[0].astype(np.int64)
    np.savez_compressed(os.path.join(OUT, 'train.npz'),
                        x_cont=Xtr.values, x_cat=Xcat_tr.values, y=y_tr.values,
                        timestamp=train['timestamp'].values, event_id=train['event_id'].values,
                        group=train_group)
    np.savez_compressed(os.path.join(OUT, 'valid.npz'),
                        x_cont=Xva.values, x_cat=Xcat_va.values, y=y_va.values,
                        timestamp=valid['timestamp'].values, event_id=valid['event_id'].values,
                        group=valid_group)

    with open(os.path.join(OUT, 'refs.json'), 'w', encoding='utf-8') as f:
        json.dump({'label_map': LABEL_MAP, 'cat_maps': refs['cat_maps']},
                  f, ensure_ascii=False, indent=2)

    print('\n===== 完成 =====')
    print(f'  连续特征 {Xtr.shape[1]} 列，类别特征 {Xcat_tr.shape[1]} 列')
    print(f'  train: x_cont={Xtr.shape}  x_cat={Xcat_tr.shape}  y={y_tr.shape}')
    print(f'  valid: x_cont={Xva.shape}  x_cat={Xcat_va.shape}  y={y_va.shape}')


if __name__ == '__main__':
    main()
