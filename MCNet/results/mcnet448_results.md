# MCNet-448 初步结果汇总

训练数据：GFNet `train/glunet_448x448_occlusion`；测试：`test/mscoco_1k_448x448`。
快速评估使用 200 个测试样本，ACE 单位像素，AUC 越高越好。

| 实验 | 配置 | 步数 | ACE | AUC@20 | 结论 |
|---|---|---|---|---|---|
| A0 pixel | 448, scales 8/4/2, pixel disp | 5,000 | 60.99 | 0.00 | 学不动 |
| A0 normalized | 448, scales 8/4/2, normalized | 2,360 | 64.95 @2k | 0.00 | NaN 后停，仍平台 |
| A1 DINOv2 | 448, scales 8/4/2, DINOv2-L frozen | 1,000 | 59.64 | 0.00 | 特征不是瓶颈 |
| 128 pretrain | 128, scales 4/2/1, batch 4 | 20,000 | 11.28 | 0.44 | 能学，但慢 |
| 448 from 128, r16 | 448, scales 8/4/2, radii 16/8/4 | 1,000 | 47.16 | 0.00 | encoder 迁移有帮助 |
| 448 from 128, r32 | 448, scales 8/4/2, radii 32/8/4 | 1,000 | 60.78 | 0.00 | 更大半径更差 |
| 448 s421 AMP | 448, scales 4/2/1, radii 16/8/4, AMP | 1,000 | 47.08 | 0.01 | 1/4 起点也没有突破 |

## 观察

1. 128 上模型可以学习，说明数据/标签/训练循环本身没有问题。
2. 448 上所有 local-correlation 变体都停在接近零位移的解，AUC@3/5/10 基本为 0。
3. 128 encoder 初始化能把 ACE 从 ~60 拉到 ~47，但 decoder 仍然学不会大位移。
4. 半径 32 和 1/4 起点都没有改善，说明问题不是“窗口略小”或“尺度略粗”。

## 下一步

在最粗尺度实现 global correlation 或全局 4 点初始化，先给出粗略 H，再用
112/224/448 的 local correlation 做残差 refine。相关代码和实验记录会继续更新。
