# RibNex-MI 论文写作纲要与硬约束（PAPER_BRIEF）

两位写作 agent 并行工作，各写自己名下的 `.tex` 片段文件，由主 agent 合并为
`paper/main.tex`。**不要修改本文件，不要写别人名下的文件。**

## 0. 论文基本信息

* 中文题目：**RibNex-MI：面向跨会话运动想象解码的黎曼纤维 Nexus 网络**
* 英文题目：**RibNex-MI: A Riemannian Fiber-Bundle Nexus Network for Cross-Session
  Motor Imagery Decoding**
* 语言：**中文正文**（与同仓库 `../SpatialPolyConv/main_revision_v3.tex` 风格一致）
* 版式：`\documentclass[10pt,twocolumn,a4paper]{article}` + `ctex`，
  参考文献用行内 `thebibliography`（**不用** `.bib`）
* 一句话定位：以共享脑功能连接图为底空间，以每个电极的多频带黎曼脑电状态为局部
  纤维，以不同运动想象命令为全局截面，再用 NexusNet 聚合多脑区高阶关系，实现
  跨会话、跨被试的轻量运动意图解码；公开数据承担主体实验，气动手套与慧创设备
  只承担外部概念验证。

## 1. 核心问题陈述（Introduction 与 Problem Formulation 必须一致）

> 不同被试与不同采集会话的 EEG 分布存在显著偏移，而传统图模型又容易丢失 SPD
> 协方差结构。如何在共享脑功能连接骨架上，保留节点级黎曼状态并建模不同运动
> 命令的全脑状态截面，从而实现稳定的跨被试、跨会话运动想象解码？

三个研究假设（正文中显式编号 H1/H2/H3，并在实验章节逐一对应到具体消融）：

* **H1**：节点级黎曼表示优于全局向量化。
* **H2**：共享功能连接底空间优于完全固定或完全动态图。
* **H3**：命令截面建模优于普通全连接分类。

## 2. 数学化表述（必须严谨，不能只写比喻）

* 底空间 $\mathcal{B}=(V,E,A_0)$，$A_0=\alpha A_{\mathrm{physical}}+(1-\alpha)A_{\mathrm{functional}}$，
  $A_0$ **只用训练集**构建。
* 纤维：节点 $v_n$ 在试次 $i$ 的局部状态
  $F_{i,n}=\{t_{i,n}^{b,m}\}_{b,m}$，其中 $t_{i,n}^{b,m}=T_i^{b,m}[n,:]$，
  $T_i^{b,m}=\log\big[(G^b)^{-1/2}C_i^{b,m}(G^b)^{-1/2}\big]$，
  $C_i^{b,m}=\frac{1}{T_w-1}X_i^{b,m}(X_i^{b,m})^\top+\epsilon I \in \mathcal{S}_{++}^N$，
  其中 $T_w$ 为**时间子窗**长度（本条曾误写为 $T$，即整个试次长度；以 SPEC §1 的
  $T_w$ 为准，Agent A 的正文已按 $T_w$ 书写）。
* 命令：**不要**写成"每个命令是一根纤维"。方法部分必须写成——不同运动想象命令
  在共享底空间上形成不同的**全局截面** $s_c:\mathcal{B}\to\mathcal{E}$。
  引言/讨论里可以保留"不同命令对应不同纤维状态"的通俗说法，但要在方法处收紧。
* 损失：$\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+\lambda_1\mathcal{L}_{\mathrm{proto}}
  +\lambda_2\mathcal{L}_{\mathrm{base}}$，三项都要给出显式公式。
* 必须诚实说明纤维丛类比的**边界**：这是离散、有限维的类比结构，$A_0$ 固定时
  底空间是有限图而非光滑流形；不要声称构造了严格意义上的主丛/联络。
  在方法末尾或讨论中用一小段写明"几何类比的适用范围与不严格之处"。

## 3. 数据集事实（**不得写错，这是审稿人最容易抓的点**）

* **BCIC-IV-2a**：9 名被试，22 通道 EEG，250 Hz，两次不同日期的会话；四类为
  **左手、右手、双脚、舌部运动想象**。
  ⚠️ **绝对禁止**写成握拳、张手、伸展、握物等具体手部动作。
* **Shin hBCI**：29 名健康被试的同步 EEG+NIRS，任务含左/右手运动想象与心算；
  公开预处理版本为 30 通道、200 Hz。第一篇只用其 EEG 部分做左/右手二分类。
* **HEFMI-ICH**：17 名健康被试 + 20 名脑出血患者；左/右手 MI；32 通道 EEG、
  90 通道 fNIRS；EEG 256 Hz、fNIRS 11 Hz；fNIRS 设备为慧创 NirScan；
  原始数据、预处理试次与代码均已公开。第一篇只用其 EEG 部分作临床外部验证。
* NexusNet 原文报告在 BCIC-IV-2a 上约 78.78% 准确率，参数约 3.44K，
  约 0.88M FLOPs。引用时写明"原文报告"，不要当成我们复现得到的数字。

参考文献锚点（写 `thebibliography` 时用）：
BCI Competition IV `https://www.bbci.de/competition/iv/`；
NexusNet（ResearchGate 392346150）；
Shin et al. 2017 EEG+NIRS 开放数据集；
HEFMI-ICH（Scientific Data, `https://www.nature.com/articles/s41597-025-06100-7`）。
其余方法类引用（EEGNet、ShallowConvNet、FBCNet、ATCNet、EEG Conformer、FBCSP、
MDM/Tangent Space、DGCNN、BrainGNN、PathoGeoNet 等）按常规学术格式列出；
**不确定的年份/卷期宁可写得保守，也不要编造 DOI 或页码**。

## 4. 章节分工

### Agent A → `paper/part_A_intro_method.tex`

* 标题块、作者占位、中文摘要、关键词（摘要中**不得**出现任何未获得的实验数值；
  用"在多个公开数据集上系统评估"这类表述，并在需要数字处写 `TBD`）
* 1 引言
* 2 相关工作：2.1 运动想象 EEG 解码 / 2.2 MI-BCI 的黎曼几何 / 2.3 图与 Nexus 建模
  / 2.4 纤维丛启发的神经表示 / 2.5 跨被试与跨会话泛化
* 3 问题形式化：EEG 试次、SPD 流形、共享底空间、局部纤维、命令截面、分类目标
* 4 方法 RibNex-MI：4.1 总体架构 / 4.2 多频带预处理 / 4.3 黎曼协方差表示 /
  4.4 会话重心化（Riemannian session recentering）/ 4.5 节点保持的纤维构造 /
  4.6 Nexus 底空间建模 / 4.7 命令截面原型头 / 4.8 损失函数与复杂度
* 需要 2 张图：`figures/Fig1_architecture.pdf`（总体架构）、
  `figures/Fig2_fiber_bundle.pdf`（底空间-纤维-截面示意）。你**不需要**画图，
  但要写好 `\includegraphics` + 详细 caption，并在 `paper/FIGURE_SPECS.md` 里
  写清每张图应该画什么（主 agent 后续据此生成）。

### Agent B → `paper/part_B_experiments_discussion.tex`

* 5 实验：5.1 数据集 / 5.2 评估协议 / 5.3 基线 / 5.4 实现细节 / 5.5 主结果 /
  5.6 消融 / 5.7 跨会话结果 / 5.8 跨被试与少样本 / 5.9 鲁棒性 / 5.10 可解释性与
  可视化 / 5.11 气动手套概念验证
* 6 讨论：纤维丛的实际含义、脑区关系解释、临床适用边界、局限性
* 7 结论
* `thebibliography`（全篇统一，含 Agent A 会用到的条目；Agent A 只使用
  `\cite{key}`，**由你统一定义所有 key**。为此你必须先写好一份
  `paper/BIB_KEYS.md` 列出所有 `\cite` key 及其含义，Agent A 会读它。
  若 Agent A 需要的 key 不在其中，主 agent 合并时会补齐。）
* **所有结果表格必须是带完整表头、列名、per-subject 行的"待填充"表**：
  数值单元格统一写 `TBD`（或 `--` 表示不适用）。**一个数字都不要编。**
  正文中描述结果的句子写成占位模板，例如
  "在被试内跨会话协议下，RibNex-MI 的平均准确率为 TBD\%（表~\ref{tab:main}）"。
* 表格清单（至少）：主结果表（BCIC-IV-2a 跨会话，per-subject × 4 指标）、
  LOSO 表、少样本表（0/5/10/20 shot）、跨数据集表、消融表（覆盖 §5 全部 11 项
  消融 + 「普通动态连接统计＋同一分类器」关键对照）、效率表（参数/FLOPs/延迟/内存）、
  统计检验表（Friedman + Wilcoxon + Holm + 95% CI）。
* 5.2 必须写明：主结果是**被试内跨会话（session1 训练 / session2 测试）**，
  **不是**随机 7:3；所有标准化、黎曼均值、功能底图、特征选择只用训练数据。

## 5. 基线清单（5.3 必须完整列出，分四组）

* 传统 MI：CSP+LDA、CSP+SVM、FBCSP、Riemannian MDM、Tangent Space+LDA
* 深度 EEG：EEGNet、ShallowConvNet、FBCNet、ATCNet、EEG Conformer
* 图模型：GCN、DGCNN、BrainGNN、**原版 NexusNet**
* 几何与本文变体：黎曼特征+MLP、黎曼特征+GCN、黎曼节点特征+NexusNet、完整 RibNex-MI

## 6. 消融清单（5.6 必须逐项对应表格行）

原始 NexusNet / 去掉黎曼表示 / 全局切空间向量 / 去掉纤维编码 / 固定物理图 /
仅功能图 / GCN 替换 Nexus / 去掉截面原型 / 去掉会话对齐 / 单频带 / 去掉时间子窗口，
外加关键对照：**普通动态连接统计 + 同一分类器**（用于证明"纤维丛结构"不是对普通
动态特征的重命名）。

## 7. 十条必须避免的错误（写作时逐条自查，并在最终报告里逐条确认）

1. 不能把 BCIC-IV-2a 四类写成四种手部动作。
2. 不能把同一个全局向量复制给全部节点（方法描述里要明确反对这种做法）。
3. 不能把四个普通 Linear 层称为四种 Nexus。
4. 不能使用随机 7:3 划分作为主结果。
5. 不能让测试被试参与黎曼均值、功能底图或标准化计算。
6. 不能只讲纤维丛概念，却没有纤维张量、投影映射和约束损失。
7. **不能提前写 85% 以上准确率、推理延迟或性能提升数字**——一切未获得的数值写 `TBD`。
8. 不能仅凭手套动作演示声称临床康复效果。
9. 不能在第一篇同时堆入 EEG–fNIRS、NexusNet、黎曼、纤维丛、SNN、Transformer
   和专家路由（本篇 = EEG-only，无 SNN、无 Transformer、无专家路由）。
10. 不能把气动手套作为算法成立的必要条件。

## 7b. 论文贡献（四条，正文 §1 末以 `enumerate` 列出）

1. **节点保持的黎曼纤维表示** —— 多频带 SPD 映射至公共切空间，同时保留每个电极对应的
   局部结构，避免全局向量化破坏图节点语义。
2. **Nexus 功能连接底空间** —— 构建命令无关的共享脑功能连接底空间，用 Nexus Fusion
   建模空间、路径、邻域、中心性等高阶多节点关系。
3. **命令条件纤维截面** —— 把运动想象命令建模为共享底空间上的全局脑电状态截面，
   通过原型约束实现类内聚合与类间分离。
4. **严格泛化评估** —— 多个公开数据集上的跨会话、跨被试、少样本与跨数据集验证，
   并以公开数据完成外部概念验证。

## 8. 与代码的一致性

方法章节的符号、张量形状、模块名必须与 `SPEC.md` §1 一致
（`(B,Nb,Nw,N,N)` → `(B,N,S,N)` → `(B,N,d)` → `(B,d)`，`s=b\cdot N_w+m`）。
写作前**先读 `SPEC.md`**，实现细节（4.8 复杂度、5.4 实现细节）以 SPEC 为准。
如果发现 SPEC 与本 BRIEF 冲突，在最终报告里指出，不要自行改文件。

## 9. 交付形式

* 只写 `.tex` **片段**（不含 `\documentclass`/`\begin{document}` 的部分由主 agent
  拼装；Agent A 负责提供 preamble 建议写在 `paper/PREAMBLE.tex`）。
* 中文标点、术语统一：底空间 / 纤维 / 截面 / 会话重心化 / 命令原型 / 高阶关系。
* 不要 `git commit`。
* 最终报告里列出：你写了哪些文件、有多少个 `TBD` 占位、你引用了哪些 `\cite` key、
  以及你对第 7 节十条的逐条自查结论。
