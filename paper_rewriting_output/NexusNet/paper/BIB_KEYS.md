# BIB_KEYS —— RibNex-MI 全篇 `\cite{}` key 权威清单

本文件由 **Agent B** 维护，是全篇参考文献 key 的**唯一权威来源**。
`paper/part_B_experiments_discussion.tex` 末尾的 `thebibliography` 与本表**逐条一一对应**。

* Agent A 只使用 `\cite{key}`，**不要**自行新增 key。若确实需要本表没有的文献，
  在自己的 `.tex` 里用 `% NEED-BIB: <描述>` 注释标出，由主 agent 合并时补齐。
* 标 `⚠ verify` 的条目在 `thebibliography` 里带 `% TODO: verify` 注释：
  这些条目的**作者、年份、卷期或页码存在不确定性**，定稿前必须人工核对。
* 命名规范：`第一作者姓小写 + 年份`；同姓同年加后缀（如 `song2020` / `song2023`）；
  数据集与模型锚点允许用语义名（`hefmi2025`、`nexusnet2025`）。

统计：**73** 个 key。

---

## A. 数据集锚点（5）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `brunner2008` | 技术报告 | Brunner, Leeb, Müller-Putz, Schlögl, Pfurtscheller. *BCI Competition 2008 – Graz Data Set A*. Graz University of Technology, 2008. | BCIC-IV-2a 数据集原始技术描述（9 被试 / 22 通道 / 250 Hz / 两会话 / 左手·右手·双脚·舌部 MI） |
| `bcicomp4` | 网站 | Berlin Brain-Computer Interface. *BCI Competition IV* 竞赛官网. `https://www.bbci.de/competition/iv/` | 数据集来源网址，§1 与 §5.1 中与 `brunner2008` 并列引用 |
| `tangermann2012` | 期刊 | Tangermann et al. "Review of the BCI Competition IV." *Frontiers in Neuroscience*, 6:55, 2012. | BCI Competition IV 官方综述，引用竞赛与数据集协议 |
| `shin2017` | 期刊 | Shin, von Lühmann, Blankertz, Kim, Jeong, Hwang, Müller. "Open Access Dataset for EEG+NIRS Single-Trial Classification." *IEEE TNSRE*, 25(10):1735–1745, 2017. | Shin hBCI 数据集（29 被试、EEG+NIRS、30 通道、200 Hz；本文只用 EEG） |
| `hefmi2025` | 期刊（数据描述） | HEFMI-ICH 数据集描述论文，*Scientific Data*, 2025. `s41597-025-06100-7` ⚠ verify（作者列表、卷号、文章号待核） | 17 健康 + 20 脑出血患者；32 通道 EEG / 90 通道 fNIRS（慧创 NirScan）；EEG 256 Hz / fNIRS 11 Hz；本文只用 EEG 部分作临床外部验证 |

## B. 直接对标的骨干方法（1）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `nexusnet2025` | 预印本 / 会议 | NexusNet: 面向 EEG 运动想象解码的 Nexus 关系融合轻量网络，2025. ResearchGate 392346150. ⚠ verify（作者、正式出处、年份待核） | 本文底空间关系聚合模块的来源；原文报告 BCIC-IV-2a 约 78.78% 准确率、约 3.44K 参数、约 0.88M FLOPs（引用时必须写"原文报告"） |

## C. 传统 MI 解码与空间滤波（6）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `wolpaw2002bci` | 期刊 | Wolpaw, Birbaumer, McFarland, Pfurtscheller, Vaughan. "Brain–Computer Interfaces for Communication and Control." *Clinical Neurophysiology*, 113(6):767–791, 2002. | BCI 的经典定义与领域奠基综述；§1 第 1 段、§6.3 临床边界 |
| `ramoser2000` | 期刊 | Ramoser, Müller-Gerking, Pfurtscheller. "Optimal Spatial Filtering of Single Trial EEG During Imagined Hand Movement." *IEEE Trans. Rehabil. Eng.*, 8(4):441–446, 2000. | CSP 原始方法，CSP+LDA / CSP+SVM 基线 |
| `blankertz2008` | 期刊 | Blankertz, Tomioka, Lemm, Kawanabe, Müller. "Optimizing Spatial Filters for Robust EEG Single-Trial Analysis." *IEEE Signal Processing Magazine*, 25(1):41–56, 2008. | CSP 的正则化与稳健实现，2.1 相关工作 |
| `ang2008` | 会议 | Ang, Chin, Zhang, Guan. "Filter Bank Common Spatial Pattern (FBCSP) in Brain-Computer Interface." *Proc. IJCNN*, 2390–2397, 2008. | FBCSP 基线与多频带思想的来源 |
| `ang2012` | 期刊 | Ang, Chin, Wang, Guan, Zhang. "Filter Bank Common Spatial Pattern Algorithm on BCI Competition IV Datasets 2a and 2b." *Frontiers in Neuroscience*, 6:39, 2012. | FBCSP 在 BCIC-IV-2a 上的标准配置，用于设定基线超参 |
| `lotte2018` | 期刊 | Lotte et al. "A Review of Classification Algorithms for EEG-Based Brain–Computer Interfaces: A 10 Year Update." *Journal of Neural Engineering*, 15(3):031005, 2018. | 传统与现代 MI 分类器综述，2.1 |

## D. 黎曼几何与 SPD 表示（12）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `barachant2012` | 期刊 | Barachant, Bonnet, Congedo, Jutten. "Multiclass Brain–Computer Interface Classification by Riemannian Geometry." *IEEE Trans. Biomed. Eng.*, 59(4):920–928, 2012. | Riemannian MDM 基线；AIRM 度量与黎曼均值分类 |
| `barachant2013` | 期刊 | Barachant, Bonnet, Congedo, Jutten. "Classification of Covariance Matrices Using a Riemannian-Based Kernel for BCI Applications." *Neurocomputing*, 112:172–178, 2013. | Tangent Space + LDA 基线；切空间投影 |
| `congedo2017` | 期刊 | Congedo, Barachant, Bhatia. "Riemannian Geometry for EEG-Based Brain-Computer Interfaces: A Primer and a Review." *Brain-Computer Interfaces*, 4(3):155–174, 2017. | 2.2 黎曼几何综述；度量与均值定义 |
| `yger2017` | 期刊 | Yger, Berar, Lotte. "Riemannian Approaches in Brain-Computer Interfaces: A Review." *IEEE TNSRE*, 25(10):1753–1762, 2017. | 2.2 综述与方法定位 |
| `moakher2005` | 期刊 | Moakher. "A Differential Geometric Approach to the Geometric Mean of Symmetric Positive-Definite Matrices." *SIAM J. Matrix Anal. Appl.*, 26(3):735–747, 2005. | SPD 几何均值的存在唯一性与迭代求解 |
| `pennec2006` | 期刊 | Pennec, Fillard, Ayache. "A Riemannian Framework for Tensor Computing." *Int. J. Computer Vision*, 66(1):41–66, 2006. | SPD 流形上的 log/exp 映射与统计 |
| `karcher1977` | 期刊 | Karcher. "Riemannian Center of Mass and Mollifier Smoothing." *Comm. Pure Appl. Math.*, 30(5):509–541, 1977. | Karcher（Fréchet）均值定义 |
| `huang2017` | 会议 | Huang, Van Gool. "A Riemannian Network for SPD Matrix Learning." *Proc. AAAI*, 2036–2042, 2017. | SPDNet；深度 SPD 表示的相关工作 |
| `brooks2019` | 会议 | Brooks, Schwander, Barbaresco, Schneider, Cord. "Riemannian Batch Normalization for SPD Neural Networks." *Proc. NeurIPS*, 2019. | SPD 网络的归一化，2.2 与 4.4 会话重心化对照 |
| `ju2022tensorcspnet` | 期刊 | Ju, Guan. "Tensor-CSPNet: A Novel Geometric Deep Learning Framework for Motor Imagery Classification." *IEEE TNNLS*, 2022. ⚠ verify（正式卷期页码待核，2022 为早期访问） | §2.2 相关工作；§6.4 列为未纳入的几何深度学习基线 |
| `kobler2022tsmnet` | 会议 | Kobler, Hirayama, Zhao, Kawanabe. "SPD Domain-Specific Batch Normalization to Crack Interpretable Unsupervised Domain Adaptation in EEG." *Proc. NeurIPS*, 2022. ⚠ verify（页码待核） | TSMNet；与 4.4 会话重心化目标重叠，§6.4 列为未纳入基线 |
| `chen2010` | 期刊 | Chen, Wiesel, Eldar, Hero. "Shrinkage Algorithms for MMSE Covariance Estimation." *IEEE Trans. Signal Processing*, 58(10):5016–5029, 2010. | OAS 协方差收缩估计（`trial_covariance(estimator="oas")`） |

## E. 深度 EEG 解码（7）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `lawhern2018` | 期刊 | Lawhern, Solon, Waytowich, Gordon, Hung, Lance. "EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain–Computer Interfaces." *Journal of Neural Engineering*, 15(5):056013, 2018. | EEGNet 基线 |
| `schirrmeister2017` | 期刊 | Schirrmeister et al. "Deep Learning with Convolutional Neural Networks for EEG Decoding and Visualization." *Human Brain Mapping*, 38(11):5391–5420, 2017. | ShallowConvNet 基线 |
| `mane2021` | 预印本 | Mane, Chew, Chua, Ang, Robinson, Vinod, Lee, Guan. "FBCNet: A Multi-View Convolutional Neural Network for Brain-Computer Interface." arXiv:2104.01233, 2021. ⚠ verify（是否已有正式出处） | FBCNet 基线；多频带深度模型对照 |
| `altaheri2023` | 期刊 | Altaheri, Muhammad, Alsulaiman. "Physics-Informed Attention Temporal Convolutional Network for EEG-Based Motor Imagery Classification." *IEEE Trans. Industrial Informatics*, 19(2):2249–2258, 2023. | ATCNet 基线 |
| `song2023` | 期刊 | Song, Zheng, Liu, Gao. "EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization." *IEEE TNSRE*, 31:710–719, 2023. | EEG Conformer 基线 |
| `roy2019` | 期刊 | Roy, Banville, Albuquerque, Gramfort, Falk, Faubert. "Deep Learning-Based Electroencephalography Analysis: A Systematic Review." *Journal of Neural Engineering*, 16(5):051001, 2019. | 2.1 深度 EEG 综述 |
| `craik2019` | 期刊 | Craik, He, Contreras-Vidal. "Deep Learning for Electroencephalogram (EEG) Classification Tasks: A Review." *Journal of Neural Engineering*, 16(3):031001, 2019. | 2.1 补充综述 |

## F. 图神经网络与高阶关系建模（7）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `kipf2017` | 会议 | Kipf, Welling. "Semi-Supervised Classification with Graph Convolutional Networks." *Proc. ICLR*, 2017. | GCN 基线；对称归一化邻接 |
| `defferrard2016` | 会议 | Defferrard, Bresson, Vandergheynst. "Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering." *Proc. NeurIPS*, 3844–3852, 2016. | 谱图卷积，2.3 |
| `song2020` | 期刊 | Song, Zheng, Song, Cui. "EEG Emotion Recognition Using Dynamical Graph Convolutional Neural Networks." *IEEE Trans. Affective Computing*, 11(3):532–541, 2020. | DGCNN 基线；可学习邻接 |
| `li2021` | 期刊 | Li, Zhou, Dvornek et al. "BrainGNN: Interpretable Brain Graph Neural Network for fMRI Analysis." *Medical Image Analysis*, 74:102233, 2021. | BrainGNN 基线；脑图可解释性 |
| `schlichtkrull2018` | 会议 | Schlichtkrull, Kipf, Bloem, van den Berg, Titov, Welling. "Modeling Relational Data with Graph Convolutional Networks." *Proc. ESWC*, 593–607, 2018. | 多关系图卷积，为"四种 Nexus 关系"提供形式化依据 |
| `feng2019` | 会议 | Feng, You, Zhang, Ji, Gao. "Hypergraph Neural Networks." *Proc. AAAI*, 3558–3565, 2019. | 高阶关系建模，2.3 与 6.2 |
| `newman2010` | 专著 | Newman. *Networks: An Introduction*. Oxford University Press, 2010. | 度中心性 / 特征向量中心性定义 |

## G. 纤维丛与几何深度学习（6）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `steenrod1951` | 专著 | Steenrod. *The Topology of Fibre Bundles*. Princeton University Press, 1951. | 纤维丛、截面的严格定义；6.1 说明类比边界时引用 |
| `kobayashi1963` | 专著 | Kobayashi, Nomizu. *Foundations of Differential Geometry, Volume I*. Interscience Publishers, 1963. | 主丛与联络的严格定义；用于说明本文**未**构造严格主丛 |
| `bronstein2021` | 预印本 | Bronstein, Bruna, Cohen, Veličković. "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." arXiv:2104.13478, 2021. | 2.4 几何深度学习统一框架 |
| `cohen2019` | 会议 | Cohen, Weiler, Kicanaoglu, Welling. "Gauge Equivariant Convolutional Networks and the Icosahedral CNN." *Proc. ICML*, 1321–1330, 2019. | 2.4 纤维/规范场启发的网络；离散化处理的先例 |
| `weiler2021coordinate` | 预印本 | Weiler, Forré, Verlinde, Welling. "Coordinate Independent Convolutional Networks: Isometry and Gauge Equivariant Convolutions on Riemannian Manifolds." arXiv:2106.06020, 2021. | §2.4、§4.8、§6.1 几何类比边界 |
| `bodnar2022sheaf` | 会议 | Bodnar, Di Giovanni, Chamberlain, Liò, Bronstein. "Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs." *Proc. NeurIPS*, 2022. ⚠ verify（页码待核） | §6.1：图上的层（sheaf）是比纤维丛更贴近本文实际对象的形式化工具 |

## H. 跨被试 / 跨会话迁移与少样本（9）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `zanini2018` | 期刊 | Zanini, Congedo, Jutten, Said, Berthoumieu. "Transfer Learning: A Riemannian Geometry Framework With Applications to Brain–Computer Interfaces." *IEEE Trans. Biomed. Eng.*, 65(5):1107–1116, 2018. | 黎曼重心化对齐的直接来源（4.4 会话重心化） |
| `rodrigues2019` | 期刊 | Rodrigues, Jutten, Congedo. "Riemannian Procrustes Analysis: Transfer Learning for Brain–Computer Interfaces." *IEEE Trans. Biomed. Eng.*, 66(8):2390–2401, 2019. | 更强的黎曼对齐方法，2.5 与消融讨论 |
| `he2020` | 期刊 | He, Wu. "Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach." *IEEE Trans. Biomed. Eng.*, 67(2):399–410, 2020. | 欧氏对齐对照，2.5 |
| `jayaram2016` | 期刊 | Jayaram, Alamgir, Altun, Schölkopf, Grosse-Wentrup. "Transfer Learning in Brain-Computer Interfaces." *IEEE Computational Intelligence Magazine*, 11(1):20–31, 2016. | 2.5 迁移学习分类体系（含 transductive 假设讨论） |
| `jayaram2018moabb` | 期刊 | Jayaram, Barachant. "MOABB: Trustworthy Algorithm Benchmarking for BCIs." *Journal of Neural Engineering*, 15(6):066011, 2018. | §5.2 评估协议与基准可比性 |
| `wu2022` | 期刊 | Wu, Xu, Lu. "Transfer Learning for EEG-Based Brain–Computer Interfaces: A Review of Progress Made Since 2016." *IEEE Trans. Cognitive and Developmental Systems*, 14(1):4–19, 2022. | 2.5 综述；校准负担问题陈述 |
| `saha2020` | 期刊 | Saha, Baumert. "Intra- and Inter-Subject Variability in EEG-Based Sensorimotor Brain-Computer Interface: A Review." *Frontiers in Computational Neuroscience*, 13:87, 2020. | 引言中的分布偏移动机 |
| `snell2017` | 会议 | Snell, Swersky, Zemel. "Prototypical Networks for Few-Shot Learning." *Proc. NeurIPS*, 4077–4087, 2017. | 命令原型头（4.7）与少样本协议 |
| `pathogeonet2025` | 预印本 | PathoGeoNet: 基于手工几何纤维统计的病理信号表示网络，2025. ⚠ verify（作者、正式出处、年份待核） | `fiber_statistics` 手工纤维读取的来源；"纤维统计 + LDA" 基线 |

## I. 神经生理与功能连接（5）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `pfurtscheller1999` | 期刊 | Pfurtscheller, Lopes da Silva. "Event-Related EEG/MEG Synchronization and Desynchronization: Basic Principles." *Clinical Neurophysiology*, 110(11):1842–1857, 1999. | ERD/ERS；μ/β 频带选择依据 |
| `pfurtscheller2001` | 期刊 | Pfurtscheller, Neuper. "Motor Imagery and Direct Brain-Computer Communication." *Proceedings of the IEEE*, 89(7):1123–1134, 2001. | 运动想象的神经基础；引言 |
| `lachaux1999` | 期刊 | Lachaux, Rodriguez, Martinerie, Varela. "Measuring Phase Synchrony in Brain Signals." *Human Brain Mapping*, 8(4):194–208, 1999. | PLV 功能连接定义 |
| `nolte2004` | 期刊 | Nolte, Bai, Wheaton, Mari, Vorbach, Hallett. "Identifying True Brain Interaction from EEG Data Using the Imaginary Part of Coherency." *Clinical Neurophysiology*, 115(10):2292–2307, 2004. | 相干性连接的容积传导陷阱；功能底图构建的注意事项 |
| `bastos2016` | 期刊 | Bastos, Schoffelen. "A Tutorial Review of Functional Connectivity Analysis Methods and Their Interpretational Pitfalls." *Frontiers in Systems Neuroscience*, 9:175, 2016. | 6.2 功能连接解释边界 |

## J. 临床康复与外部设备（3）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `cervera2018` | 期刊 | Cervera et al. "Brain-Computer Interfaces for Post-Stroke Motor Rehabilitation: A Meta-Analysis." *Annals of Clinical and Translational Neurology*, 5(5):651–663, 2018. | 6.3 临床适用边界：康复有效性需 RCT 级证据 |
| `biasiucci2018` | 期刊 | Biasiucci et al. "Brain-Actuated Functional Electrical Stimulation Elicits Lasting Arm Motor Recovery After Stroke." *Nature Communications*, 9:2421, 2018. | 6.3 闭环 BCI 康复的证据等级参照 |
| `polygerinos2015` | 期刊 | Polygerinos, Wang, Galloway, Wood, Walsh. "Soft Robotic Glove for Combined Assistance and At-Home Rehabilitation." *Robotics and Autonomous Systems*, 73:135–143, 2015. | 5.11 气动手套硬件形态参照 |

## K. 优化、统计检验与软件（12）

| key | 类型 | 文献 | 用途 |
|---|---|---|---|
| `kingma2015` | 会议 | Kingma, Ba. "Adam: A Method for Stochastic Optimization." *Proc. ICLR*, 2015. | 优化器 |
| `loshchilov2019` | 会议 | Loshchilov, Hutter. "Decoupled Weight Decay Regularization." *Proc. ICLR*, 2019. | AdamW 权重衰减 |
| `friedman1937` | 期刊 | Friedman. "The Use of Ranks to Avoid the Assumption of Normality Implicit in the Analysis of Variance." *J. American Statistical Association*, 32(200):675–701, 1937. | Friedman 检验 |
| `wilcoxon1945` | 期刊 | Wilcoxon. "Individual Comparisons by Ranking Methods." *Biometrics Bulletin*, 1(6):80–83, 1945. | Wilcoxon 符号秩检验 |
| `holm1979` | 期刊 | Holm. "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics*, 6(2):65–70, 1979. | 多重比较 Holm 校正 |
| `demsar2006` | 期刊 | Demšar. "Statistical Comparisons of Classifiers over Multiple Data Sets." *Journal of Machine Learning Research*, 7:1–30, 2006. | 多模型比较流程（Friedman + 后验检验） |
| `efron1993` | 专著 | Efron, Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall, 1993. | Bootstrap 95% 置信区间 |
| `paszke2019` | 会议 | Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." *Proc. NeurIPS*, 8024–8035, 2019. | 实现环境 |
| `floyd1962` | 期刊 | Floyd. "Algorithm 97: Shortest Path." *Communications of the ACM*, 5(6):345, 1962. | `route` 关系的最短路径计算 |
| `harris2020` | 期刊 | Harris et al. "Array Programming with NumPy." *Nature*, 585:357–362, 2020. | 数值实现环境 |
| `virtanen2020` | 期刊 | Virtanen et al. "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." *Nature Methods*, 17:261–272, 2020. | 滤波器设计与统计检验实现 |
| `pedregosa2011` | 期刊 | Pedregosa et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12:2825–2830, 2011. | LDA / SVM 基线实现 |

---

## 需要人工核对的 8 条（定稿前必须处理）

1. `hefmi2025` —— 作者列表、卷号、文章号（DOI 已知：`10.1038/s41597-025-06100-7`，仍需核对）。
2. `nexusnet2025` —— 作者、正式发表出处（目前仅有 ResearchGate 392346150）。
3. `mane2021` —— 是否已从 arXiv 转为正式发表。
4. `ju2022tensorcspnet` —— 正式卷期与页码（2022 年为 IEEE 早期访问版本）。
5. `kobler2022tsmnet` / `bodnar2022sheaf` —— NeurIPS 论文集页码。
6. `pathogeonet2025` —— 作者与正式出处；若无法核实，应从正文中删除该基线的文献引用
   （保留方法描述并标注为"自实现的手工纤维统计对照"）。
7. 全部 `⚠ verify` 条目在 `thebibliography` 中均有 `% TODO: verify` 行内注释，可用
   `grep -n "TODO: verify" paper/part_B_experiments_discussion.tex` 定位。
