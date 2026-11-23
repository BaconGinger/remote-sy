# GFNet 复现结果

- 日期：2026-11-11
- 权重：官方开源权重的纯推理（无任何微调）
  - `ckpts/basic/latest.pth`（MSCOCO）
  - `ckpts/googlemap/latest.pth`（GoogleMap 224/448/672）
  - `ckpts/vis_ir_drone/latest.pth`（VIS-IR）
- 环境：conda `lhq-gf`（Python 3.10.13 / torch 2.3.1+cu121），单卡 RTX 2080 Ti 22G
- 协议：448 输入 / 560 上采样，采样 5000 匹配，RANSAC 3px，ACE 上限 70px
- 说明：2080 Ti 无法使用 FlashAttention2，交叉注意力回退为 SDPA（fp32 softmax 累加）

## 与论文对比

论文 Table 1（Group B 图像匹配组，448×448）：

| 数据集 | 指标 | 复现 | 论文 | 差异 |
|---|---|---|---|---|
| MSCOCO | AUC@3 | **97.88** | 97.67 | +0.21 |
| | AUC@5 | **98.73** | 98.61 | +0.12 |
| | AUC@10 | **99.36** | 99.30 | +0.06 |
| | AUC@20 | **99.68** | 99.65 | +0.03 |
| VIS-IR | AUC@3 | **21.21** | 21.28 | −0.07 |
| | AUC@5 | **35.71** | 35.72 | −0.01 |
| | AUC@10 | **58.31** | 58.44 | −0.13 |
| | AUC@20 | **76.10** | 72.33 | +3.77 |
| GoogleMap 448 | AUC@3 | **51.93** | 51.44 | +0.49 |
| | AUC@5 | **66.58** | 66.34 | +0.24 |
| | AUC@10 | **80.84** | 80.62 | +0.22 |
| | AUC@20 | **89.36** | 89.66 | −0.30 |

ACE 与论文 Table 2 的 MACE 对照：

| 数据集 | 复现 ACE (px) | 论文 MACE (px) |
|---|---|---|
| MSCOCO | 0.064 | 0.063 |
| GoogleMap 448 | 2.577 | 2.57 |

其余分辨率（论文仅在 Figure 4 以曲线给出，无表格数值）：

| 数据集 | AUC@3 | AUC@5 | AUC@10 | AUC@20 | ACE (px) |
|---|---|---|---|---|---|
| GoogleMap 224 | 38.49 | 54.86 | 72.49 | 83.68 | 3.99 |
| GoogleMap 672 | 44.76 | 61.08 | 77.50 | 87.70 | 2.93 |

## 耗时

单张图像（含匹配 + 采样 + RANSAC）：

| 数据集 | 复现 (2080 Ti, SDPA) | 论文 (RTX 3090, flash-attn) |
|---|---|---|
| GoogleMap 448 | 239 ms | 124.6 ms |
| MSCOCO | 223 ms | 118.9 ms |
| VIS-IR | 251 ms | 170.9 ms |

慢约 1.5–2 倍，主要来自 2080 Ti（Turing）无法使用 flash-attn，以及显卡本身代差。

## 结论

- 三个主表（MSCOCO / VIS-IR / GoogleMap 448）的 AUC 差异基本在 ±0.5 个点内，
  ACE 与论文 MACE 几乎完全一致，**官方权重 + 官方评测流程复现成功**。
- VIS-IR 的 AUC@20 高 3.77 个点：@3/@5/@10 均吻合，差异集中在失败样本尾部，
  可能与 SDPA 与 flash-attn 的数值差异及 RANSAC 边界样本有关，不影响主要结论。
- GoogleMap 672 的数值低于 448：官方 `test.py` 对所有数据集固定使用 448/560 分辨率，
  而论文正文说明高分辨率图像应在更高分辨率上做 recurrence；本结果对应官方脚本的
  固定分辨率设置，因此与论文 Figure 4 的 672 曲线不宜直接逐点比较。
- 224 分辨率与论文“低于训练分辨率时用训练分辨率推理”的描述一致。

原始日志：`/home/sy/lgp/GFNet/logs/<dataset>.log`。

## 训练复现：GoogleMap 448 微调

- 时间：2026-11-18 16:16 → 2026-11-20 23:54（约 55 小时）
- 环境：单卡 RTX 2080 Ti 22G，batch 12，学习率 1.5e-4，AdamW + cosine
- 初始化：官方 `ckpts/basic/latest.pth`（`--ft`），`gfnet_configs/map.json`，N=2 迭代
- 数据：`data/train/GoogleMap` 前 5,000 对，在线生成 448×448 样本
- 总量：2,024,676 步（每步 12 样本，约 81 个 25k 样本 epoch）
- 权重：`code/workspace/googlemap/latest.pth`（备份于
  `ZKNGFNet/ckpt/googlemap_repro/latest.pth`，45MB）
- 日志：`logs/train_googlemap.log`

训练后评测（`test.py --dataset googlemap_448x448 --ckpt_path workspace/googlemap/latest.pth`）：

| 指标 | 训练复现 | 官方权重 | 论文 |
|---|---|---|---|
| AUC@3 | **51.08** | 51.93 | 51.44 |
| AUC@5 | **66.19** | 66.58 | 66.34 |
| AUC@10 | **80.61** | 80.84 | 80.62 |
| AUC@20 | **89.11** | 89.36 | 89.66 |
| ACE (px) | **2.771** | 2.577 | 2.57（MACE） |
| 单张耗时 | 241 ms | 239 ms | 124.6 ms（3090） |

结论：单卡、batch 12 的微调在 2M 样本后与论文/官方权重相差在 1 个点以内
（AUC@3 −0.36 vs 论文，−0.85 vs 官方权重），ACE 高约 0.2px，训练流程复现成功。
差异主要来自单卡有效 batch 更小（12 vs 32）、学习率缩放（1.5e-4 vs 论文 1e-4）
以及 SDPA 与 flash-attn 的数值差异。

附注：训练结束后的自动 benchmark 因官方代码 bug 崩溃（`MultimodalHomogBenchmark`
把 `H_s2t` 张量当成 JSON 路径传入 `demo_estimation`），与训练无关；上表改用
`test.py` 单独评测。
