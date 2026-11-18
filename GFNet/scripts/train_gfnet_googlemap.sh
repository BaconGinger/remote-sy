#!/usr/bin/env bash
# GFNet 第二阶段：在 GoogleMap 448 数据集上微调（basic 权重初始化）
# 官方配方：2,000,000 样本，batch 12/GPU（单卡），N=2 iterations
set -euo pipefail

cd /home/sy/lgp/GFNet/code
export TORCH_HOME=/home/sy/lgp/GFNet/.cache/torch
export PYTHONPATH=/home/sy/lgp/GFNet/code/third_party/romatch_pkg${PYTHONPATH:+:$PYTHONPATH}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=16

PY=/home/sy/anaconda3/envs/lhq-gf/bin
LOG=/home/sy/lgp/GFNet/logs/train_googlemap.log
mkdir -p /home/sy/lgp/GFNet/logs

echo "===== $(date '+%F %T') START googlemap fine-tune =====" | tee -a "$LOG"
"$PY/torchrun" --nproc_per_node=1 --nnodes=1 --master_port=1112 \
    -m train \
    --conf_path gfnet_configs/map.json \
    --dataset googlemap \
    --gpu_batch_size 12 \
    --ft --ft_ckpt ckpts/basic/latest.pth \
    --dont_log_wandb \
    2>&1 | tee -a "$LOG"
echo "===== $(date '+%F %T') END   googlemap fine-tune =====" | tee -a "$LOG"
