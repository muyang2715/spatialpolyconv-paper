# TABLE_INDEX —— RibNex-MI 表格与图的填充索引

本文件由 **Agent B** 维护，供 `scripts/60_summarize_results.py` 与后续自动填表使用。
它回答三个问题：**每张表/图由哪个脚本产生数据**、**读哪个 `results.csv`**、
**每个单元格对应长表里的哪一行**。

`src/utils/io.py` 约定的长表列为
`[dataset, protocol, model, subject, session, fold, metric, value]`；
本文所有表格单元格都能唯一定位为该长表的一次
`(dataset, protocol, model, subject|fold, metric)` 查询。
**当前所有数值单元格均为 `TBD`（不适用为 `--`）；填表脚本只允许用真实落盘结果替换，
缺失的组合必须保留 `TBD`，不得插值、不得留空、不得编造。**

---

## 0. 命名约定

### 0.1 `dataset` 取值

| 取值 | 含义 |
|---|---|
| `bci2a` | BCIC-IV-2a |
| `shin` | Shin hBCI（仅 EEG，左/右手二分类） |
| `hefmi_healthy` | HEFMI-ICH 健康组（仅 EEG） |
| `hefmi_ich` | HEFMI-ICH 脑出血患者组（仅 EEG） |
| `bci2a->shin` | 跨数据集迁移方向（源`->`目标） |
| `shin->hefmi_healthy` | 同上 |
| `hefmi_healthy->hefmi_ich` | 同上 |

### 0.2 `protocol` 取值

必须与 `src/training/splits.py` 的 `PROTOCOLS` 键一致：
`within_subject_cross_session`、`loso`、`few_shot`、`within_session_cv`
（最后一个仅调试用，**不进入任何表格**）；跨数据集迁移用 `cross_dataset`，
鲁棒性用 `within_subject_cross_session`（扰动信息放在 `exp_name` 里，见 §7）。

### 0.3 `model` 取值

| 论文中的行名 | `model` 字符串 | 来源 |
|---|---|---|
| CSP + LDA | `csp_lda` | `scripts/10_run_csp_baselines.py` |
| CSP + SVM | `csp_svm` | `scripts/10_run_csp_baselines.py` |
| FBCSP | `fbcsp` | `scripts/10_run_csp_baselines.py` |
| Riemannian MDM | `riemann_mdm` | `scripts/11_run_riemann_baselines.py` |
| Tangent Space + LDA | `tangent_lda` | `scripts/11_run_riemann_baselines.py` |
| EEGNet | `eegnet` | `MODEL_REGISTRY` |
| ShallowConvNet | `shallow_convnet` | `MODEL_REGISTRY` |
| FBCNet | `fbcnet` | `MODEL_REGISTRY` |
| ATCNet | `atcnet` | `MODEL_REGISTRY` |
| EEG Conformer | `eeg_conformer` | `MODEL_REGISTRY` |
| GCN | `gcn` | `MODEL_REGISTRY` |
| DGCNN | `dgcnn` | `MODEL_REGISTRY` |
| BrainGNN | `braingnn` | `MODEL_REGISTRY` |
| NexusNet（原版） | `nexusnet_original` | `MODEL_REGISTRY` |
| 黎曼特征 + MLP | `riemann_mlp` | `MODEL_REGISTRY` |
| 黎曼特征 + GCN | `riemann_gcn` | `MODEL_REGISTRY` |
| 黎曼节点特征 + NexusNet | `riemann_nexusnet` | `MODEL_REGISTRY` |
| 纤维统计 + LDA | `fiber_stat_lda` | ⚠ **SPEC 未注册**，见下 |
| 动态连接统计 + 同一分类器 | `dyn_conn_stats` | ⚠ **SPEC 未注册**，见下 |
| RibNex-MI（完整） | `ribnex_mi` | `MODEL_REGISTRY` |

⚠ `fiber_stat_lda` 与 `dyn_conn_stats` 这两个名字**不在 `SPEC.md` §3 的
`MODEL_REGISTRY` 固定注册名列表中**，但它们所需的特征函数已在 SPEC §2 中定义
（`fiber_statistics` 与 `dynamic_connectivity_stats`）。落盘时请沿用上表的字符串；
若代码 agent 选用了别的名字，请在此处改表而不是改论文行名。

### 0.4 消融变体的 `model` 取值

统一写成 `ribnex_mi_<ID>`，`ID` 与表~`tab:ablation` 的 ID 列一一对应：

`ribnex_mi_A0`(=`ribnex_mi`)、`_A1`、`_A2`、`_A3`、`_A4`、`_A5`、`_A5a`、`_A5b`、
`_A5c`、`_A6`、`_A7`、`_A8`、`_A9`、`_A10`、`_A11`、`_A12`。
另有两个损失权重敏感性行（正文段落，非表格行）：`ribnex_mi_lam1_0`、`ribnex_mi_lam2_0`。

### 0.5 `metric` 取值

主指标来自 `src/evaluation/metrics.py` 的 `METRIC_KEYS`：
`accuracy`、`balanced_accuracy`、`macro_f1`、`kappa`（可选 `nll`）。
效率指标用同一长表的扩展 metric 名：
`params`（个）、`flops`（次）、`latency_ms`、`preproc_ms`、`peak_mem_mb`。
统计检验量：`mean_rank`、`delta_acc`、`ci_low`、`ci_high`、`effect_size_r`、
`p_raw`、`p_holm`。

### 0.6 百分数换算

`metrics.py` 的 `accuracy` / `balanced_accuracy` 返回 **0--1** 取值，
而表格中标注 `(\%)` 的列显示 **0--100**。填表脚本必须乘 100 并保留两位小数；
`macro_f1` 与 `kappa` 列保持 0--1 取值，保留三位小数。

---

## 1. `tab:datasets` —— 数据集事实表

* **位置**：§5.1，`table*`
* **性质**：**非实验结果表**，不由结果 CSV 填充。
* **填充来源**：`scripts/00_verify_bci2a.py` 产出的
  `outputs/audit_<dataset>/audit.csv`（试次数、类别分布、采样率、通道数、会话数）。
* **当前 TBD 单元格**：Shin 与 HEFMI 的「会话数/被试」「试次数/会话」「每类试次数」
  共 6 处。需对每个数据集各跑一次审计脚本后回填。
* **禁止**：BCIC-IV-2a 的四类名只能是「左手 / 右手 / 双脚 / 舌部运动想象」。

## 2. `tab:hparams` —— 超参搜索空间与选定值

* **位置**：§5.4，`table*`
* **填充来源**：`outputs/cross_session_bci2a/config.yaml`（由
  `write_config_snapshot` 落盘）中被内层验证选中的配置。
* **「选定值」列 12 处 TBD**：搜索空间列是设计决定，**不要改动**；只回填选定值。
* 若不同折选出了不同超参，表中填**最常被选中的值**，并在 caption 里补一句说明；
  不允许只报告最优折的取值。

## 3. `tab:main` —— BCIC-IV-2a 跨会话逐被试准确率（主结果）

* **位置**：§5.5，`table*`（20 行 × 11 列）
* **产生脚本**：`scripts/21_run_cross_session.py`
  （传统基线由 `10_run_csp_baselines.py --protocol within_subject_cross_session`
  与 `11_run_riemann_baselines.py --protocol within_subject_cross_session` 补齐；
  原版 NexusNet 由 `12_reproduce_nexusnet.py` 补齐）
* **结果文件**：`outputs/cross_session_bci2a/results.csv`
* **单元格查询**：
  * S$k$ 列 → `dataset=bci2a, protocol=within_subject_cross_session,
    model=<见 §0.3>, subject=<k>, metric=accuracy`，对 5 个种子取均值
  * `Mean±Std` 列 → 上述 9 个被试均值的均值 $\pm$ 标准差
* **TBD 数量**：200（表内）+ 1（caption）（20 行 × 10 数值列）

## 4. `tab:main_metrics` —— 主结果四指标汇总

* **位置**：§5.5，`table*`（20 行 × 4 指标）
* **结果文件**：同 §3
* **单元格查询**：`metric ∈ {accuracy, balanced_accuracy, macro_f1, kappa}`，
  先按被试聚合再跨被试求均值 $\pm$ 标准差
* **TBD 数量**：80

## 5. `tab:stats` —— 配对统计检验

* **位置**：§5.5 末，`table*`（19 行 × 5 列 + 参考行）
* **产生脚本**：`scripts/60_summarize_results.py`，内部调用
  `src/evaluation/statistics.py` 的 `friedman_test`、`wilcoxon_signed_rank`、
  `holm_correction`、`bootstrap_ci`、`paired_comparison_table`
* **输入**：`outputs/cross_session_bci2a/results.csv`（`metric=accuracy`，逐被试）
* **输出**：`outputs/summary/stats.md`，再据此填表
* **caption 内还有 3 处 TBD**：Friedman 统计量、$df$、$p$
* **TBD 数量**：96（表内）+ 3（caption）
* **注意**：$n=9$，`wilcoxon_signed_rank` 请走精确分支；Holm 校正的比较数为 **19**。

## 6. `tab:ablation` —— 消融与关键对照

* **位置**：§5.6，`table*`（16 行 × 4 数值列）
* **产生脚本**：`scripts/30_run_ablation.py`
* **结果文件**：`outputs/ablation_bci2a/results.csv`
* **行数自查**：共 16 行 = 完整模型 1 行（A0）+ 变体 15 行（A1--A12 共 12 项，其中 A5 另带
  A5a/A5b/A5c 三个 $\alpha$ 敏感性行）→ **满足「≥ 12 行消融」的要求**。
  A12 为关键对照（普通动态连接统计 + 同一分类器）。
* **$\Delta$ 列**：由该行 `accuracy` 减去 `ribnex_mi_A0` 的 `accuracy`，
  单位为百分点，正数带 `+`。A0 行的 $\Delta$ 恒为 `--`。
* **「假设」列**：设计固定值（H1/H2/H3），**填表脚本不得改写**。
* **TBD 数量**：63（表内）+ 4（正文 $\lambda_1$/$\lambda_2$ 敏感性句）

## 7. `tab:robust` —— 测试侧扰动鲁棒性

* **位置**：§5.9，`table*`（14 行 × 4 列）
* **产生脚本**：`scripts/31_run_robustness.py`
* **结果文件**：每种扰动一个实验目录，便于并行与追溯：

| 表中行 | `exp_name` |
|---|---|
| 无扰动（参考） | `robust_bci2a_clean` |
| 随机删除 10/30/50\% 通道 | `robust_bci2a_chdrop10` / `chdrop30` / `chdrop50` |
| 加性噪声 SNR 20/10/5 dB | `robust_bci2a_snr20` / `snr10` / `snr5` |
| 时间窗偏移 $\pm0.25$/$\pm0.50$ s | `robust_bci2a_shift025` / `shift050` |
| 功能底图扰动 10/30\% 边 | `robust_bci2a_graph10` / `graph30` |
| 电极数降至 16 / 10 | `robust_bci2a_ch16` / `ch10` |
| 重复佩戴空间偏差 | `robust_bci2a_spatialmix` |

* **列**：`model=ribnex_mi` / 主结果中最强的深度基线（由 §3 结果决定，
  填表时在 caption 注明具体是哪一个）/ `model=nexusnet_original`
* **TBD 数量**：55

## 8. `tab:efficiency` —— 参数量 / FLOPs / 时延 / 内存

* **位置**：§5.9，`table*`（16 行 × 5 列）
* **产生方式**：训练脚本（`21_run_cross_session.py`、`12_reproduce_nexusnet.py`）
  在每折结束后调用 `src/training/engine.py` 的 `count_params`、`estimate_flops`、
  `measure_latency`，把结果作为额外 metric 行写入**同一** `results.csv`
  （`metric ∈ {params, flops, latency_ms, preproc_ms, peak_mem_mb}`，
  `subject=all`、`fold=0`）。传统基线的对应值由 `10/11_run_*_baselines.py` 写出。
* **`preproc_ms`**：只有需要纤维/协方差/滤波器组输入的模型才有值；
  纯 raw 输入的深度模型该列为 `--`（表中已如此标注，**不要改成 0**）。
* **固定值行（不要覆盖）**：`NexusNet（原文报告）` 一行的 `3.44` 与 `0.88`
  是文献值（`\cite{nexusnet2025}`，带 $^\dagger$ 脚注），其余列为 `--`。
* **TBD 数量**：68（表内）+ 1（caption 中的 CPU 型号）

## 9. `tab:crossdataset` —— 跨数据集迁移

* **位置**：§5.7，`table*`（10 行 × 6 数值列 + 通道数行）
* **产生脚本**：`scripts/40_run_cross_dataset.py`
* **结果文件**：`outputs/cross_dataset/results.csv`，`protocol=cross_dataset`，
  `dataset` 取 §0.1 的三个箭头形式
* **「交集通道数」行**：2 处 TBD（2a$\to$Shin、Shin$\to$HEFMI），
  由 `40_run_cross_dataset.py` 在日志中打印的电极交集大小回填；
  HEFMI 健康$\to$患者一列为 `32`（同一采集系统，无需取交集）
* **TBD 数量**：68（含 2 处通道数）

## 10. `tab:loso` —— 跨被试留一

* **位置**：§5.8，`table*`（20 行 × 11 数值列）
* **产生脚本**：`scripts/22_run_loso.py`（+ 两个基线脚本 `--protocol loso`）
* **结果文件**：`outputs/loso_bci2a/results.csv`
* **单元格查询**：S$k$ 列 → `protocol=loso, subject=<k>, metric=accuracy`
  （`subject` 即被留出的测试被试，`Fold.name` 为 `heldout_S<k>`）；
  最后一列 → `metric=kappa` 的 9 折平均
* **TBD 数量**：220

## 11. `tab:fewshot` —— 少样本校准

* **位置**：§5.8，`table*`（12 行 × 4 列 + 1 个汇总格）
* **产生脚本**：`scripts/23_run_few_shot.py --shots 0,5,10,20`
* **结果文件**：`outputs/few_shot_bci2a/results.csv`，`protocol=few_shot`
* **shot 数的定位**：`fold` 列直接存 `Fold.name`（形如 `S3_shot10`），
  填表时用正则 `_shot(\d+)$` 提取；`n_shots` 也在 `Fold.info` 中
* **最后一格**：「达到 0-shot 最强基线水平所需 shot 数」，
  由填表脚本在 {0,5,10,20} 上取最小满足者；若 20-shot 仍未达到，写 `>20`
* **TBD 数量**：49

---

## 12. 图规格

两张图由后续绘图脚本生成（建议 `src/evaluation/visualization.py` +
一个 `scripts/` 入口）。**图中不得出现任何未经测量的数值**；在真实结果就绪前，
只应生成结构占位图或直接留空不编译。

### `fig:interp` → `figures/Fig3_interpretability.pdf`

* **引用位置**：§5.10（单栏 `figure`，`width=\linewidth`）
* **数据来源**：`scripts/03_build_nexus_graph.py` 落盘的 $A_0$ 与四种关系矩阵
  （只用训练折构建），以及 `nexus_relations()` 返回的
  `{"spatial","route","neighbor","centrality"}`
* **建议版式**：3 行
  * 第 1 行（子图 a，3 联）：$A_{\mathrm{physical}}$、$A_{\mathrm{functional}}$、
    $A_0$ 三张 $22\times22$ 热图，共用一个色标（顺序色图，如 `viridis`），
    坐标轴刻度为 `BCI2A_CH_NAMES`（每 3 个标一个，避免拥挤）
  * 第 2 行（子图 a 续，3 联）：`spatial`、`route`、`neighbor` 三张 $22\times22$
    热图，**各自独立色标**（三者数值量级不同，共用色标会误导）
  * 第 3 行（子图 b + c）：左 = `centrality` 在头皮 2D 投影上的散点/插值图
    （电极位置来自 `electrode_positions`），右 = 按 4 个命令类别分组的关系聚合
    权重箱线图（用于展示底空间的类别无关性）
* **尺寸**：宽度按单栏 8.4 cm，总高约 11 cm，字号 $\ge$ 6 pt
* **必须在 caption 中保留的免责说明**：相干性对容积传导敏感，本图仅为描述性证据，
  不作解剖连接推断（已写入 `.tex`，绘图时不要与 caption 冲突）

### `fig:proto` → `figures/Fig4_section_prototypes.pdf`

* **引用位置**：§5.10（单栏 `figure`，`width=\linewidth`）
* **数据来源**：
  * 子图 a：`RibNexMI` forward 返回的 `z` (B,d) 与
    `CommandSectionHead.prototypes` (K,d)，取自主结果协议某一代表折
    （建议 S1，caption 中注明）；降维（PCA 或 t-SNE）**只在训练折上 fit**
  * 子图 b：`src/geometry/fiber.py` 的 `fiber_statistics` 输出 (B,N,D_stat)
    与 `FIBER_STAT_NAMES`
* **建议版式**：1 行 2 列（或上下 2 行，视纵横比）
  * 子图 a：二维散点，左半按**类别**着色（4 色）+ 4 个原型用大号星号标出；
    右半同一投影但按**会话**着色（2 色）以显示跨会话位移
  * 子图 b：$N\times D_{\mathrm{stat}}$ 效应量热图（行=电极，列=纤维统计量名），
    用发散色图（0 居中），列标签用 `FIBER_STAT_NAMES`
* **尺寸**：宽度 8.4 cm，总高约 7 cm
* **必须遵守**：降维投影只用训练折拟合；不得因绘图需要使用测试标签

---

## 13. 汇总脚本的输出对应关系

`scripts/60_summarize_results.py` 扫描 `outputs/*/results.csv` 后应产出：

| 输出文件 | 对应本文表格 |
|---|---|
| `outputs/summary/main_table.csv` | `tab:main` + `tab:main_metrics` 的原始汇总 |
| `outputs/summary/main_table.tex` | `tab:main`（booktabs） |
| `outputs/summary/ablation.tex` | `tab:ablation`（booktabs） |
| `outputs/summary/stats.md` | `tab:stats` 与其 caption 中的 Friedman 三个量 |

**硬约束（与 `SPEC.md` §3 一致）**：若某个实验没有结果，输出里写 `--` 或 `TBD`，
**绝对不要填任何编造数字**。回填时逐格替换，不要整表重写，以免丢掉本文
caption 中的方法学说明与脚注。

---

## 14. 计数速查（自查用）

| 表 | 表内 TBD | caption 内 TBD |
|---|---|---|
| `tab:datasets` | 6 | 1 |
| `tab:hparams` | 12 | 0 |
| `tab:main` | 200 | 1 |
| `tab:main_metrics` | 80 | 0 |
| `tab:stats` | 96 | 3 |
| `tab:ablation` | 63 | 0 |
| `tab:crossdataset` | 68 | 0 |
| `tab:loso` | 220 | 0 |
| `tab:fewshot` | 49 | 0 |
| `tab:robust` | 55 | 0 |
| `tab:efficiency` | 68 | 1 |
| **合计** | **917** | **6** |

全文 TBD 共 **993** 处，其中 923 处在表格环境内（含 caption），70 处在正文。

其余 TBD 出现在正文占位句、§5.4 的硬件/软件版本、§5.11 的手套演示指标中。
以 `grep -o TBD paper/part_B_experiments_discussion.tex | wc -l` 为准。
