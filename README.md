# SOC 日志威胁检测（FT-Transformer 三分类）

对脱敏安全日志做三分类：**benign（良性）/ suspicious（可疑）/ malicious（恶意）**。
模型采用 **FT-Transformer**（论文 *Revisiting Deep Learning Models for Tabular Data*, NeurIPS 2021）。

## 一、项目结构

```
.
├── preprocess.py        # 数据预处理：parquet -> 特征 x_cont / x_cat / y
├── train_ft.py          # 训练 FT-Transformer + 输出指标 / 混淆矩阵 / loss 曲线
├── rtdl_revisiting_models.py  # FT-Transformer 模型源码（已内置，无需 pip 安装）
├── 优化报告.md           # 特征泄漏修复与前后指标对比报告
├── 进度报告.md           # 口语化进度说明
├── requirements.txt     # 依赖
└── data/                # ← 请把 3 个 parquet 数据放到这里（见下文）
```

## 二、准备数据（重要）

本仓库**不含数据**（数据较大且私有，单独分发）。请把下面 3 个文件放到本目录下的 `data/` 文件夹里：

| 文件名 | 说明 |
|---|---|
| `train.parquet` | 训练集（有标签） |
| `valid_input.parquet` | 验证集输入 |
| `valid_answer_private.parquet` | 验证集答案 |

最终结构应为：

```
data/
├── train.parquet
├── valid_input.parquet
└── valid_answer_private.parquet
```

## 三、安装依赖

```bash
pip install -r requirements.txt
```

> torch 用 CPU 版即可（`pip install torch` 默认装 CPU 版），速度慢一些但能跑；有 NVIDIA 显卡可自行装 CUDA 版。
>
> FT-Transformer 模型源码已内置在本仓库的 `rtdl_revisiting_models.py` 中，`train_ft.py` 直接引用本地文件，**无需另外安装**（`requirements.txt` 里也没有这个包）。

## 四、运行

**第 1 步：预处理**（把日志转成模型能用的特征）

```bash
python preprocess.py
```

会在 `features/` 下生成 `train.npz` / `valid.npz` / `refs.json`。

**第 2 步：训练 + 出指标**

```bash
python train_ft.py --val_frac 0.1 --epochs 3
```

输出包括：官方验证集上的 acc / macro-F1 / micro-F1 / weighted-F1 / macro-AUC、混淆矩阵、每类 precision/recall/F1，以及 `plots/loss_curve.png`（train / dev / valid 三条 loss 曲线）。

常用参数（详见 `train_ft.py` 顶部注释）：

- `--epochs`：训练轮数（默认 10；本项目数据较简单，1~3 轮即可）
- `--weight_mode`：类别权重，`none` / `sqrt`(默认) / `inv`
- `--val_frac`：dev 占比，`0` 表示 100% 训练、跳过早停
- `--limit N`：只随机取 N 行做快速冒烟测试

## 五、结果说明

修复特征泄漏后，官方验证集指标约：macro-F1 ≈ 0.85，malicious 召回 ≈ 0.99。
详见 `优化报告.md`。
