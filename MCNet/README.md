# MCNet-448 on GFNet data

本目录是 MCNet 在 448×448 分辨率上适配 GFNet 数据的实验工程。

## 目录结构

```
MCNet/
├── README.md                 # 本文件
├── EXPERIMENTS.md            # 实验命令与结果记录
├── patches/
│   └── mcnet448_local_changes.patch   # 相对上游 MCNet 的全部修改
├── results/
│   └── mcnet448_results.md   # 结果汇总
├── scripts/
│   └── run_ablations.sh      # 消融命令
└── code/                     # 上游 MCNet + 本地修改（独立 git 仓库）
```

`code/` 是独立的嵌套 git 仓库，分支 `feature/mcnet448-gfnet`，保留完整提交历史；
父仓库只跟踪 README / 实验记录 / patch / 脚本 / 结果，`code/`、权重和日志被忽略。

## 环境与数据

- Python 环境：`/home/sy/anaconda3/envs/lhq-gf`（torch 2.3.1 + cu121，kornia 0.8.2）
- GFNet 数据：`/home/sy/lgp/ZKNGFNet/output_directory/cvpr25_dataset`
- DINOv2 权重：`/home/sy/lgp/GFNet/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth`
- GPU：单卡 RTX 2080 Ti 22GB；448 全分辨率阶段需要 `--amp` 才能放进显存

## 快速开始

```bash
cd /home/sy/lgp/MCNet/code

# 3 尺度 baseline（1/8, 1/4, 1/2）
python train448.py --dataset basic --backbone basic \
  --scales 8 4 2 --iters 2 2 2 --radii 16 8 4 \
  --disp-param normalized --batch-size 2 --lr 2e-4 \
  --device cuda --log-dir logs448/A0

# 评估
python eval448.py --checkpoint logs448/A0/model_final.pth --dataset basic

# DINOv2 / mask / 4 尺度 / 微调命令见 EXPERIMENTS.md 和 scripts/run_ablations.sh
```

## 当前结论（2026-12-04）

- MCNet 在 128×128 的 GFNet 数据上可以学习，但收敛很慢（20k 步 ACE ≈ 11.3）。
- 在 448×448 上，local correlation + 4 点回归从零训练、normalized 参数化、
  DINOv2 特征、128 预训练初始化、放大半径、1/4 起点等方案都没有突破
  ACE ≈ 47–65 / AUC@3≈0 的平台。
- 当前瓶颈不是标签或数据接口，而是 **448 大位移下 56/112 尺度的局部相关
  搜索无法提供可学习的全局信号**。
- 下一步：在最粗尺度加入 global correlation / 全局 4 点初始化，再交给
  112/224/448 做局部 refine。

详细曲线、命令和失败原因见 [EXPERIMENTS.md](EXPERIMENTS.md)。
