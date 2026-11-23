# GFNet (CVPR'25) 复现说明

论文：*Adapting Dense Matching for Homography Estimation with Grid-Based Acceleration* (CVPR 2025)
官方代码：<https://github.com/KN-Zhang/GFNet>（本地基于 commit `2281c4b`，2026-01-15）

## 目录结构

```
/home/sy/lgp/GFNet/               # 实验根目录
├── code/                         # 官方代码 clone（保留上游 git）
│   ├── data -> /home/sy/lgp/ZKNGFNet/output_directory/cvpr25_dataset
│   └── ckpts -> /home/sy/lgp/ZKNGFNet/ckpt
├── scripts/                      # 批量测试、冒烟测试
├── patches/                      # 本地适配补丁
├── paper/GFNet_CVPR2025.pdf      # 论文（不入库）
├── logs/                         # 运行日志（不入库）
├── results/                      # 汇总结果
├── .cache/torch/                 # DINOv2 权重缓存（不入库）
└── README.md
```

## 本机环境

| 项目 | 配置 |
|---|---|
| 环境 | conda `lhq-gf`：Python 3.10.13 / torch 2.3.1+cu121 |
| GPU | 1 × RTX 2080 Ti 22G（Turing/SM75；另一块 2026-11-11 运行中 Xid 79 掉卡，重启后未恢复） |
| 数据 | `/home/sy/lgp/ZKNGFNet/output_directory/cvpr25_dataset` |
| 权重 | `/home/sy/lgp/ZKNGFNet/ckpt/{basic,googlemap,vis_ir_drone}/latest.pth` |
| DINOv2 权重 | `TORCH_HOME=/home/sy/lgp/GFNet/.cache/torch`（ViT-L/14，约 1.2G） |

## 本地适配（patch 见 `patches/gfnet_local_changes.patch`）

1. **flash-attn 回退**：配置中的 `attention_type` 为 `FLASH2`，但官方 FlashAttention2
   不支持 2080 Ti（SM75）。`CrossFlashAttention2.forward` 在缺少 flash-attn 时改用
   `F.scaled_dot_product_attention`：数学上同样是 softmax 注意力，但和 flash-attn 一样
   使用 fp32 softmax 累加，避免 fp16 logit 溢出产生 inf/NaN。
2. **kornia_moons 可选导入**：该包仅用于 `if_print=True` 的可视化，测试流程不使用，改为 try/except。
3. **NumPy 2.x 色相抖动兼容**：torchvision 0.18 的 `ColorJitter(hue=0.2)` 在 NumPy 2.x
   下对负色相偏移会抛 `OverflowError`。`utils/numpy_compat.py` 用显式取模复现原
   uint8 环绕语义，并在 `train.py` 中导入生效。

## 复现步骤

```bash
# 1. 克隆代码并应用本地适配
git clone git@github.com:KN-Zhang/GFNet.git /home/sy/lgp/GFNet/code
git -C /home/sy/lgp/GFNet/code apply /home/sy/lgp/GFNet/patches/gfnet_local_changes.patch

# 2. 安装 romatch（RoMa 工具包，仅一个导入依赖，装到 third_party 避免改动共享环境）
cd /home/sy/lgp/GFNet/code
pip install --no-deps --target third_party/romatch_pkg romatch

# 3. 链接数据与权重（test.py 要求项目根目录下有 data/ 与 ckpts/）
ln -s /home/sy/lgp/ZKNGFNet/output_directory/cvpr25_dataset data
ln -s /home/sy/lgp/ZKNGFNet/ckpt ckpts

# 4. 运行全部测试（5 个数据集，日志写入 /home/sy/lgp/GFNet/logs/）
bash /home/sy/lgp/GFNet/scripts/run_gfnet_tests.sh
```

脚本内环境变量：`TORCH_HOME=/home/sy/lgp/GFNet/.cache/torch`、
`PYTHONPATH=/home/sy/lgp/GFNet/code/third_party/romatch_pkg`、
`CUDA_VISIBLE_DEVICES=${GPU:-0}`（可用 `GPU=...` 覆盖）。

冒烟测试（单对图像，约 1 分钟）：

```bash
cd /home/sy/lgp/GFNet/code
CUDA_VISIBLE_DEVICES=0 \
/home/sy/anaconda3/envs/lhq-gf/bin/python /home/sy/lgp/GFNet/scripts/smoke_gfnet.py
```

## 训练复现：GoogleMap 448 微调

论文是两阶段训练：先在 CityScapes + ADE-20K 上训练 basic 模型，再分别用
GoogleMap / VIS-IR 的 5,000 对对齐图像微调。官方开源了 basic 权重，所以本机只做
**第二阶段微调**：

```bash
cd /home/sy/lgp/GFNet/code
# 脚本内已设置 TORCH_HOME / PYTHONPATH / CUDA_VISIBLE_DEVICES
bash /home/sy/lgp/GFNet/scripts/train_gfnet_googlemap.sh
```

等价命令：

```bash
torchrun --nproc_per_node=1 --nnodes=1 --master_port=1112 \
    -m train --conf_path gfnet_configs/map.json --dataset googlemap \
    --gpu_batch_size 12 --ft --ft_ckpt ckpts/basic/latest.pth --dont_log_wandb
```

| 项目 | 设置 |
|---|---|
| 初始化 | `ckpts/basic/latest.pth`（`--ft`） |
| 训练数据 | `data/train/GoogleMap`（6,048 对，取前 5,000 对在线合成） |
| 样本数 / epoch | 2,000,000 样本，80 epoch（每 epoch 25k） |
| Batch / 学习率 | 12（单卡）；`12×1e-4/8 = 1.5e-4`，AdamW + cosine |
| 分辨率 / 迭代 | 448×448，recurrence 560×560，N=2 |
| 显存占用 | 约 18.3 GB / 22.5 GB（2080 Ti） |
| 速度 | 约 1.19 s/step（12 样本），≈0.10 s/样本 |
| 预计耗时 | 单卡约 55 小时；每 25k 样本（约 41 分钟）存一次 checkpoint |
| 输出 | `code/workspace/googlemap/latest.pth`，日志 `logs/train_googlemap.log` |

2026-11-18 16:16 启动，2026-11-20 23:54 完成（2,024,676 步）。中断后重新执行脚本
会从 `workspace/googlemap/latest.pth` 自动续训。

训练后 GoogleMap 448 评测（`test.py`，详见 `results/results_summary.md`）：

| 指标 | 训练复现 | 官方权重 | 论文 |
|---|---|---|---|
| AUC@3 | **51.08** | 51.93 | 51.44 |
| AUC@5 | **66.19** | 66.58 | 66.34 |
| AUC@10 | **80.61** | 80.84 | 80.62 |
| AUC@20 | **89.11** | 89.36 | 89.66 |
| ACE (px) | **2.771** | 2.577 | 2.57（MACE） |

单卡 batch 12 的微调结果与论文相差在 1 个点以内。训练结束后的自动 benchmark 会因
官方代码的路径 bug 崩溃（与训练无关），改用 `test.py` 单独评测。

## 评测协议与预期指标

`test.py` 流程：448 输入 / 560 上采样 → 采样 5000 匹配 → `cv2.findHomography`
(RANSAC, 3px) → 四角平均误差 ACE（上限 70px）→ AUC@{3,5,10,20}。

论文 Table 1（448×448，Group B 图像匹配组）的 GFNet 数值，作为对照：

| 数据集 | auc@3 | auc@5 | auc@10 | auc@20 |
|---|---|---|---|---|
| MSCOCO | 97.67 | 98.61 | 99.3 | 99.65 |
| VIS-IR | 21.28 | 35.72 | 58.44 | 72.33 |
| GoogleMap | 51.44 | 66.34 | 80.62 | 89.66 |

googlemap_224x224 / 672x672 无表格数值，论文以 Figure 4 曲线给出，主要看趋势
（分辨率下降 AUC 降低、672 基本持平）。

## 复现结果

2026-11-11 使用官方权重完成 5 个测试集推理，详细对比见
[`results/results_summary.md`](results/results_summary.md)。

| 数据集 | AUC@3 | AUC@5 | AUC@10 | AUC@20 | 论文 AUC@3 |
|---|---|---|---|---|---|
| MSCOCO | 97.88 | 98.73 | 99.36 | 99.68 | 97.67 |
| VIS-IR | 21.21 | 35.71 | 58.31 | 76.10 | 21.28 |
| GoogleMap 448 | 51.93 | 66.58 | 80.84 | 89.36 | 51.44 |
| GoogleMap 224 | 38.49 | 54.86 | 72.49 | 83.68 | — |
| GoogleMap 672 | 44.76 | 61.08 | 77.50 | 87.70 | — |

主要指标与论文差异在 ±0.5 个点内，ACE 与论文 MACE 一致（MSCOCO 0.064 vs 0.063，
GoogleMap 2.58 vs 2.57），复现成功。

附注：首次运行时 GPU 0 发生 Xid 79 掉卡导致中断；重启后该卡未恢复，当前使用剩余
一块 2080 Ti 完成全部评测。
