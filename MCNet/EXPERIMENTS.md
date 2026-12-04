# MCNet-448 experiment log

All runs use the GFNet `cvpr25_dataset` basic split for training and the
MSCOCO 1k 448 split for evaluation unless noted.  Logs and checkpoints are
under `logs448/` (git-ignored); this file records commands and results.

## Results so far

| ID | Config | Steps | Eval samples | ACE | AUC@20 | Status |
|---|---|---|---|---|---|---|
| A0-pixel | 448, scales 8/4/2, radii 16/8/4, pixel disp, no mask | 5,000 | 200 | 60.99 | 0.00 | done, failed to learn |
| A0n | 448, scales 8/4/2, radii 16/8/4, normalized disp | 2,360 (stopped) | 200 | 64.95 @2k | 0.00 | NaN/plateau; stopped |
| A1-dino | 448, scales 8/4/2, DINOv2-L frozen, normalized | 1,000 | 200 | 59.64 | 0.00 | done, no improvement |
| 128-pretrain | 128, scales 4/2/1, radii 8/4/2, batch 4 | 20,000 | 200 | 11.28 | 0.44 | done; slow but learning |
| 448-from128-r16 | 448, scales 8/4/2, radii 16/8/4, init 128 | 1,000 | 200 | 47.16 | 0.00 | done; encoder transfer helps |
| 448-from128-r32 | 448, scales 8/4/2, radii 32/8/4, init 128 | 1,000 | 200 | 60.78 | 0.00 | done; worse |
| 448-s421-amp | 448, scales 4/2/1, radii 16/8/4, AMP, init 128 | 1,000 | 200 | 47.08 | 0.01 | done; no breakthrough |

## Commands

### A0 pixel baseline (3-scale)

```bash
python train448.py --dataset basic --backbone basic \
  --scales 8 4 2 --iters 2 2 2 --radii 16 8 4 \
  --disp-param pixel --batch-size 1 --num-steps 5000 \
  --eval-every 1000 --eval-samples 200 --save-every 1000 \
  --device cuda --log-dir logs448/pilot_A0_3scale
```

### Normalized 4-point training

```bash
python train448.py --dataset basic --backbone basic \
  --scales 8 4 2 --iters 2 2 2 --radii 16 8 4 \
  --disp-param normalized --batch-size 2 --lr 2e-4 --num-steps 3000 \
  --eval-every 1000 --eval-samples 200 --save-every 1000 \
  --device cuda --log-dir logs448/pilot_A0n_v2_3scale
```

### 128 pretraining

```bash
python train448.py --dataset basic --backbone basic \
  --image-size 128 --scales 4 2 1 --iters 2 2 2 --radii 8 4 2 \
  --disp-param normalized --batch-size 4 --lr 2e-4 --num-steps 20000 \
  --eval-every 5000 --eval-samples 200 --save-every 5000 \
  --device cuda --log-dir logs448/pretrain_A0_128_20k
```

### 448 fine-tune from 128 checkpoint

```bash
python train448.py --dataset basic --backbone basic \
  --scales 8 4 2 --iters 2 2 2 --radii 16 8 4 \
  --disp-param normalized --batch-size 1 --lr 1e-4 --num-steps 1000 \
  --eval-every 500 --eval-samples 200 --save-every 500 \
  --init logs448/pretrain_A0_128_20k/model_final.pth \
  --device cuda --log-dir logs448/finetune_A0_448_from128_1k_v2
```

### 448 with 1/4 coarsest scale + AMP

```bash
python train448.py --dataset basic --backbone basic \
  --scales 4 2 1 --iters 2 2 2 --radii 16 8 4 \
  --disp-param normalized --amp --batch-size 1 --lr 1e-4 --num-steps 1000 \
  --eval-every 500 --eval-samples 200 --save-every 500 \
  --init logs448/pretrain_A0_128_20k/model_final.pth \
  --device cuda --log-dir logs448/finetune_A0_448_s421_amp_from128_1k
```

## Observations

- 128 pretraining learns slowly but consistently (ACE 15.27 → 11.28 over 20k).
- 448 from scratch with local correlation stays near the zero-displacement
  predictor (ACE ~60, AUC 0), even with DINOv2 and normalized targets.
- Loading the 128 encoder into 448 improves ACE from ~60 to ~47, but not
  enough; the 4-point decoder still fails.
- Increasing the coarse radius from 16 to 32 makes training harder, not better.
- The 448 full-resolution stage (scales 4/2/1) needs AMP to fit 22GB.  It
  reached ACE 52.37 (500) → 47.08 (1000), AUC@20 0.01: no breakthrough.
- The 1/4-coarsest-scale hypothesis therefore does not explain the gap by
  itself.  The consistent result across pixel/normalized/DINOv2/radius/scale
  variants is that 448 local correlation does not learn the large GFNet
  displacements.
- Next structural step: global correlation or a global 4-point initialisation
  at the coarsest scale, followed by local refine.
