#!/usr/bin/env bash
cd "$(dirname "$0")/../code"
# Reference commands for the MCNet-448 ablations.
# Adjust DATA / PY / STEPS for your machine.  These are intentionally
# explicit rather than a single loop so each run is easy to reproduce.
set -e

PY=${PY:-python}
DATA=${DATA:-/home/sy/lgp/ZKNGFNet/output_directory/cvpr25_dataset}
OUT=${OUT:-logs448}
STEPS=${STEPS:-120000}
DINO_WEIGHTS=${DINO_WEIGHTS:-/home/sy/lgp/GFNet/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth}

# A0: MCNet-448 baseline, CNN features, no mask
$PY train448.py --data-root "$DATA" --dataset basic --backbone basic \
  --num-steps "$STEPS" --log-dir "$OUT/A0_basic_nomask"

# A1: frozen DINOv2-L/14 + adapter, no mask
# Requires facebookresearch/dinov2 weights (torch.hub) or a local cache.
$PY train448.py --data-root "$DATA" --dataset basic --backbone dino \
  --dino-weights "$DINO_WEIGHTS" \
  --num-steps "$STEPS" --log-dir "$OUT/A1_dino_nomask"

# A2: hybrid DINOv2 coarse + CNN fine, no mask
$PY train448.py --data-root "$DATA" --dataset basic --backbone hybrid \
  --dino-weights "$DINO_WEIGHTS" \
  --num-steps "$STEPS" --log-dir "$OUT/A2_hybrid_nomask"

# B0 is A0 (no mask).  B1/B2 use the same features and only change mask handling.
$PY train448.py --data-root "$DATA" --dataset basic --backbone basic \
  --use-mask --mask-mode hard --num-steps "$STEPS" --log-dir "$OUT/B1_basic_hardmask"
$PY train448.py --data-root "$DATA" --dataset basic --backbone basic \
  --use-mask --mask-mode soft --num-steps "$STEPS" --log-dir "$OUT/B2_basic_softmask"

# C: iteration allocation (same total budget is not enforced here; compare curves)
$PY train448.py --data-root "$DATA" --dataset basic --backbone basic \
  --iters 3 2 1 1 --num-steps "$STEPS" --log-dir "$OUT/C1_coarseheavy"

# Fine-tuning: start from the basic A0 checkpoint and use the same 5k real pairs.
$PY train448.py --data-root "$DATA" --dataset googlemap --backbone basic \
  --init "$OUT/A0_basic_nomask/model_final.pth" \
  --num-steps "$STEPS" --log-dir "$OUT/FT_googlemap_basic"
$PY train448.py --data-root "$DATA" --dataset vis_ir --backbone basic \
  --init "$OUT/A0_basic_nomask/model_final.pth" \
  --num-steps "$STEPS" --log-dir "$OUT/FT_visir_basic"
