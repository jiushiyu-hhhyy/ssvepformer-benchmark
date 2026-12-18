# SSVEPformer 被试独立解码与鲁棒性评估（课程论文配套代码）

在清华 Benchmark SSVEP 数据集（35 名被试、40 类目标）上复现 SSVEPformer，
并与 CCA、FBCCA 及去除注意力模块的 CNN 对照，开展被试独立 5 折交叉验证、
噪声/基线漂移/通道失效鲁棒性测试、通道裁剪与数据长度实验。

## 目录结构

```
ssvep/
├── data/            # 数据（不随代码分发，需自行下载）
│   ├── raw/         # 解压后的 S1.mat … S35.mat
│   ├── Freq_Phase.mat, 64-channels.loc, Readme.txt, Sub_info.txt
│   └── cache_9ch.npy  # 首次运行时自动生成（9 通道、已滤波）
├── src/             # 全部源代码
├── results/         # 实验结果（JSON / NPZ）
├── figs/            # 论文插图（PDF / PNG）
└── requirements.txt
```

## 环境

- Python 3.12.13；依赖见 `requirements.txt`（numpy、scipy、matplotlib、torch；
  py7zr 仅用于解压原始数据）。
- 硬件：Apple M4（24 GB），训练使用 PyTorch MPS 后端；无 MPS 时 `train.py` 自动回退到 CPU
  （如需 CUDA，将 `train.py` 第 125 行的设备选择改为 `"cuda"` 即可）。

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 数据准备

1. 从 <http://bci.med.tsinghua.edu.cn/download.html> 下载 Benchmark 数据集
   （Wang et al., IEEE TNSRE, 2017），将 `S*.mat.7z` 与 `Freq_Phase.mat` 等放入 `data/`。
2. 解压到 `data/raw/`：

```bash
for f in data/S*.mat.7z; do .venv/bin/py7zr x "$f" data/raw/; done
```

3. 首次调用 `common.load_data()` 时会读取全部 `S*.mat`，保留 Pz、PO5、PO3、POz、PO4、
   PO6、O1、Oz、O2 共 9 个通道，做 6–80 Hz 零相位带通与 50 Hz 陷波，并缓存为
   `data/cache_9ch.npy`。

## 源代码模块

| 文件 | 作用 |
|---|---|
| `common.py` | 数据读取、预处理、刺激频率表（读自 `Freq_Phase.mat`）、ITR |
| `perturb.py` | 测试时干扰：白噪声（按 SNR）、基线漂移、通道失效 |
| `models.py` | SSVEPformer 与 CNN（`attn=0`）模型 |
| `train.py` | 被试独立 5 折交叉验证训练与 13 种测试条件评估 |
| `cca_baselines.py` | CCA / FBCCA 在 8 种数据长度下的结果 → `cca_results.npz` |
| `cca_robust.py` | CCA / FBCCA 鲁棒性（与深度模型同一干扰与种子）→ `cca_robust.json` |
| `cca_channels.py` | CCA / FBCCA 通道裁剪 → `cca_channels.json` |
| `summarize.py` | 汇总表与配对 t 检验（3 个种子平均后以被试为单位） |
| `figstyle.py` | 统一配色、字体与结果文件索引 |
| `fig_*.py` | 生成 `figs/` 中的四幅图 |

## 复现步骤（均在 `src/` 下运行）

```bash
cd src
PY=../.venv/bin/python

# 1) 免训练基线
$PY cca_baselines.py
$PY cca_robust.py
$PY cca_channels.py

# 2) 主实验：{常规, 噪声增强} × {CNN, SSVEPformer} × 3 个种子，1 s 数据
$PY train.py --tag full30_noattn  --attn 0 --aug_noise 0 --seed 0
$PY train.py --tag full30_attn    --attn 1 --aug_noise 0 --seed 0
$PY train.py --tag aug30_attn0    --attn 0 --aug_noise 1 --seed 0
$PY train.py --tag aug30_attn1    --attn 1 --aug_noise 1 --seed 0
for s in 1 2; do
  for a in 0 1; do
    $PY train.py --tag full30_attn${a}_s$s --attn $a --aug_noise 0 --seed $s
    $PY train.py --tag aug30_attn${a}_s$s  --attn $a --aug_noise 1 --seed $s
  done
done

# 3) 通道裁剪（CNN，噪声增强，种子 0）
$PY train.py --tag ch_Oz              --attn 0 --aug_noise 1 --chans Oz
$PY train.py --tag ch_O1OzO2          --attn 0 --aug_noise 1 --chans O1,Oz,O2
$PY train.py --tag ch_PO3POzPO4O1OzO2 --attn 0 --aug_noise 1 --chans PO3,POz,PO4,O1,Oz,O2

# 4) 数据长度（噪声增强，种子 0；1.0 s 复用 aug30_attn{0,1}）
for w in 0.5 1.5 2.0; do
  for a in 0 1; do
    $PY train.py --tag win${w}_attn$a --attn $a --aug_noise 1 --win $w
  done
done

# 5) 汇总统计与作图
$PY summarize.py
for f in fig_snr fig_confusion fig_channels fig_window; do $PY $f.py; done
```

`train.py` 的其余超参数默认值即论文设置：`--d 64 --depth 2 --k 31 --p 0.25 --r 4
--lr 1e-3 --epochs 30 --bs 128`。所有随机过程（数据划分、网络初始化、测试干扰）
均使用固定种子；不同硬件/后端上的浮点差异可能使个别数值在小数点后一位有出入。

## 说明

- SSVEPformer 原文（Chen et al., *Neural Networks*, 2023）未公开官方实现，
  本代码依据其论文（arXiv:2210.04172）独立复现。
- 课程任务说明中数据为 8 通道，实际公开数据为 64 导联；本文选用枕顶区 9 通道，
  详见论文附录。
- 原始数据集（约 4 GB）超出 GitHub 容量限制，未包含在本仓库中，请按“数据准备”自行下载。
- `results/` 中 `smoke*.json`、`abl30_*.json` 为调参阶段的探索性运行，未进入论文正文统计。
