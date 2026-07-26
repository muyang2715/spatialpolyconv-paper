# Source Inventory

## 用户提供的研究背景材料
- 文件: pasted-text.txt (完整研究计划)
- 包含: 论文定位、3个核心假设、7段式论文框架、方法设计、实验设置、讨论要点

## 核心参考文献
1. Shin et al. (2018) - Nature Scientific Data - 公开同步 EEG-NIRS 数据集 (26名被试, 0/2/3-back)
2. Yan Ying's group - ResMTN, IDSRN, Polynomial Gated Network, sparse polynomial networks
3. Frontiers in Human Neuroscience (2017) - EEG+fNIRS multisubject mental workload

## 数据集信息
- Shin2018 Dataset A: 26 subjects × 3 sessions × 3 task levels
- EEG: 30 channels, 1000 Hz
- NIRS: 36 channels, 10.4 Hz
- Tasks: 2s cue + 40s task + 20s rest
- ~234 blocks per class, ~468 for 0v2, ~702 for 3-class

## 算法框架
- DARP-Fusion: Delay-Aware Residual Polynomial Fusion
- 四个模块: 单模态编码、延迟感知对齐、残差多项式融合、分类头
- 残差多项式: y = Ax1 + Bx2 + C(x1⊗x2) + residual
- 稀疏门控: temperature-annealed gating
- 跨被试 LOSO 评估
