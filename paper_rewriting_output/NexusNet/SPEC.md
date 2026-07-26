# RibNex-MI 代码接口契约（SPEC）

本文件是**两个代码 agent 之间唯一的接口约定**。两位 agent 并行工作，各自只写
自己名下的文件，跨模块调用严格按本文件签名。**不要修改本文件，不要创建别人名下
的文件**（需要新增公共模块时，写在自己目录下并在最终报告里说明）。

运行环境：`./.venv/bin/python`（macOS arm64，**Python 3.9**）。
因此：不要用 `X | None` 类型语法（用 `Optional[X]`）、不要用 `match`、
不要用 `dict | dict`。所有文件加 `from __future__ import annotations`。

---

## 0. 已经写好的公共底座（**只读，不要改**）

| 文件 | 提供 |
|---|---|
| `src/utils/config.py` | `load_config(path)`, `merge_config`, `apply_overrides(cfg, ["a.b=1"])`, `get(cfg,"a.b",default)` |
| `src/utils/seed.py` | `set_seed(seed)`, `seed_worker` |
| `src/utils/io.py` | `exp_dir`, `records_to_long`, `write_results`, `write_config_snapshot`, `write_run_meta`, `read_results`, 常量 `RESULT_COLUMNS` |
| `src/datasets/base.py` | `EpochsBundle`（数据容器）, `make_synthetic_mi(...)`, `BCI2A_CH_NAMES`, `BCI2A_CLASS_NAMES`, `META_COLUMNS` |
| `src/evaluation/metrics.py` | `compute_metrics(y_true, y_pred, y_prob=None, n_classes=None) -> dict`, `confusion_matrix`, `METRIC_KEYS` |
| `src/training/splits.py` | `Fold`, `build_folds(protocol, meta, y, **kw)`, `within_subject_cross_session`, `loso`, `few_shot`, `within_session_cv`, `inner_validation_split`, `PROTOCOLS` |

先读这 6 个文件再动手。

---

## 1. 张量形状约定（**全局统一，任何地方不得偏离**）

记 `B` 试次数、`N` 通道/节点数、`T` 采样点数、`Nb` 频带数、`Nw` 试次内时间子窗数、
`S = Nb * Nw`（纤维序列长度）、`d` 节点嵌入维度、`K` 类别数。

| 阶段 | 变量 | 形状 | dtype |
|---|---|---|---|
| 原始试次 | `X` | `(B, N, T)` | float64 |
| 多频带滤波 | `Xb` | `(B, Nb, N, T)` | float64 |
| 频带×子窗切分 | `Xbm` | `(B, Nb, Nw, N, Tw)` | float64 |
| 协方差 (SPD) | `C` | `(B, Nb, Nw, N, N)` | float64 |
| 会话对齐后 SPD | `C_aligned` | `(B, Nb, Nw, N, N)` | float64 |
| 切空间矩阵 | `Tan` | `(B, Nb, Nw, N, N)` | float64 |
| **节点纤维** | `F` | `(B, N, S, N)` | float32 |
| 节点嵌入 | `H` | `(B, N, d)` | float32 |
| 试次表示 | `z` | `(B, d)` | float32 |
| logits | `logits` | `(B, K)` | float32 |

**节点纤维 `F` 的定义（本文核心，务必按此实现）**：对切空间对称矩阵
`Tan[i, b, m] ∈ R^{N×N}`，取其**第 n 行**作为节点 n 在 (b,m) 下的局部特征
`t[i,n,b,m] = Tan[i,b,m][n, :] ∈ R^N`。于是
`F[i, n, s, :] = t[i, n, b(s), m(s)]`，其中 `s = b*Nw + m`（**行主序，b 外 m 内**）。

绝对禁止：把整个切空间矩阵向量化成一个全局向量后复制给所有节点（那会让所有电极
初始特征相同）。

`S` 轴的顺序 `s = b*Nw + m` 是硬约定：纤维编码器要在 `S` 轴上做时序建模时，
必须先 `reshape(B, N, Nb, Nw, N)` 再在 `Nw` 轴上做时间算子。

---

## 2. Agent C（数据 / 几何 / 图 / 传统基线）名下文件

```
src/datasets/bci2a.py  shin_hbci.py  hefmi_ich.py
src/preprocessing/filtering.py  epoching.py  artifact.py
src/geometry/covariance.py  riemann_mean.py  tangent_space.py  session_alignment.py  fiber.py
src/graph/physical_graph.py  functional_graph.py  nexus_relations.py
src/evaluation/statistics.py
configs/*.yaml
scripts/00_verify_bci2a.py  01_preprocess_bci2a.py  02_build_spd_features.py
scripts/03_build_nexus_graph.py  10_run_csp_baselines.py  11_run_riemann_baselines.py
tests/test_geometry.py  tests/test_graph.py  tests/test_datasets.py
```

### 必须导出的签名

```python
# src/datasets/bci2a.py
def load_bci2a(root: str, subjects=None, sessions=None,
               tmin: float = 0.5, tmax: float = 3.5,
               allow_synthetic: bool = True, **kw) -> EpochsBundle
# 真实数据缺失且 allow_synthetic=True 时：打印显著警告并返回 make_synthetic_mi(...)，
# 且 bundle.name 必须以 "synthetic" 开头，供下游/论文标注区分。
# 同签名要求：load_shin_hbci(...)、load_hefmi_ich(...)

# src/preprocessing/filtering.py
DEFAULT_BANDS = [(8., 12.), (12., 16.), (16., 24.), (24., 30.)]  # Hz
def bandpass_filter_bank(X, sfreq, bands=DEFAULT_BANDS, order=4) -> np.ndarray
#   (B,N,T) -> (B,Nb,N,T)；零相位（filtfilt / sosfiltfilt）
def notch_filter(X, sfreq, freq=50.0, q=30.0) -> np.ndarray

# src/preprocessing/epoching.py
def split_time_windows(Xb, sfreq, tmin, windows=[(0.5,1.5),(1.5,2.5),(2.5,3.5)]) -> np.ndarray
#   (B,Nb,N,T) -> (B,Nb,Nw,N,Tw)；tmin 为该 epoch 起点相对刺激的秒数

# src/geometry/covariance.py
def trial_covariance(Xbm, estimator: str = "oas", shrinkage: float = 0.0,
                     eps: float = 1e-6) -> np.ndarray
#   (B,Nb,Nw,N,Tw) -> (B,Nb,Nw,N,N)；必须保证输出 SPD（最小特征值 > 0）
def is_spd(C, tol: float = 1e-10) -> bool

# src/geometry/riemann_mean.py
def riemannian_mean(C, metric: str = "riemann", tol=1e-8, max_iter=100) -> np.ndarray
#   (M,N,N) -> (N,N)，AIRM 下的 Karcher 均值（Fréchet 均值），迭代式
def logm_spd(A), expm_spd(A), sqrtm_spd(A), invsqrtm_spd(A)  # (…,N,N) 批量支持
def distance_riemann(A, B) -> float

# src/geometry/tangent_space.py
class TangentSpaceMapper:                     # sklearn 风格，防泄漏靠这个类
    def __init__(self, metric="riemann", per_band=True): ...
    def fit(self, C, band_index=None) -> "TangentSpaceMapper"   # 只喂训练折
    def transform(self, C) -> np.ndarray      # (B,Nb,Nw,N,N) -> (B,Nb,Nw,N,N) 切空间矩阵
    def fit_transform(self, C) -> np.ndarray
    @property
    def references_(self) -> np.ndarray        # (Nb,N,N) 每频带参考均值 G^b
def vectorize_tangent(Tan) -> np.ndarray      # (B,Nb,Nw,N,N) -> (B, Nb*Nw*N*(N+1)/2)
#   —— 仅供"全局切空间向量"消融对照与 Tangent+LDA 基线使用

# src/geometry/session_alignment.py
class RiemannianSessionRecentering:
    def __init__(self, level="session"): ...   # "session" | "subject" | "none"
    def fit(self, C, meta, train_idx) -> "RiemannianSessionRecentering"
    def transform(self, C, meta) -> np.ndarray
    # 每个 (subject, session) 用其**训练部分**的黎曼均值 M 做白化重心化：
    #   C -> M^{-1/2} C M^{-1/2}
    # 测试会话若无标注，也只用该会话的**无标注** SPD 计算均值（无监督，允许），
    # 并在 docstring 中明确写清这一点属于 transductive 假设。

# src/geometry/fiber.py
def build_node_fibers(Tan) -> np.ndarray       # (B,Nb,Nw,N,N) -> (B,N,S,N)  见 §1
def fiber_statistics(F) -> np.ndarray          # (B,N,S,N) -> (B,N,D_stat)
#   手工纤维读取（PathoGeoNet 式）：均值、标准差、相邻窗欧氏形变、相邻窗相关性、
#   线性趋势斜率、分位数(0.25/0.5/0.75)。返回时 D_stat 固定可推导，并导出
FIBER_STAT_NAMES: List[str]                    # 与 D_stat 一一对应，供可解释性用
def dynamic_connectivity_stats(Xb, sfreq, **kw) -> np.ndarray
#   (B,Nb,N,T) -> (B,N,D)  "普通动态连接统计"对照特征（关键对照，见 PAPER_BRIEF §6）

# src/graph/physical_graph.py
def electrode_positions(ch_names) -> np.ndarray        # (N,3) 标准 10-10 球面坐标
def knn_graph(pos, k: int = 6, sigma: Optional[float] = None) -> np.ndarray  # (N,N) 对称，无自环，行未归一化
def distance_graph(pos, sigma=None) -> np.ndarray

# src/graph/functional_graph.py
def functional_connectivity(Xb, method: str = "coh", sfreq=None) -> np.ndarray
#   (B,Nb,N,T) -> (B,N,N)（频带上聚合）；method ∈ {"coh","plv","corr","cov"}
def build_base_graph(Xb_train, y_train, ch_names, alpha: float = 0.5,
                     method="coh", sfreq=None, sparsify: Optional[float] = None,
                     class_balanced: bool = True) -> np.ndarray
#   返回 A0 = alpha*A_physical + (1-alpha)*A_functional，(N,N)，对称，[0,1] 归一化。
#   A_functional 必须是**跨类别平均**（先按类求均值再对类平均，class_balanced=True），
#   且只用训练折数据。函数内部禁止接触测试数据。

# src/graph/nexus_relations.py
def nexus_relations(A0, ch_names=None, **kw) -> Dict[str, np.ndarray]
#   返回 {"spatial": (N,N), "route": (N,N), "neighbor": (N,N), "centrality": (N,)}
#   spatial: 由 A0 的空间/权重关系归一化而来
#   route:   由 A0 导出的最短路径关系（边权取 1/(A0+eps) 后 Floyd–Warshall，再核变换）
#   neighbor: 归一化局部邻域（对称归一化邻接 D^-1/2 (A+I) D^-1/2）
#   centrality: 节点中心性向量（度/特征向量中心性，归一化到均值 1）
#   必须提供 docstring 说明每个关系的数学定义与出处。

# src/evaluation/statistics.py
def friedman_test(scores) -> dict          # scores: (n_subjects, n_models)
def wilcoxon_signed_rank(a, b) -> dict     # 精确/正态近似，返回 statistic,p,n,effect_size
def holm_correction(pvals) -> np.ndarray
def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0) -> Tuple[float,float]
def paired_comparison_table(df_long, baseline_model, metric="accuracy") -> pd.DataFrame
# 纯 numpy/scipy 实现（scipy 可用）。不要依赖 statsmodels。
```

### Agent C 的脚本行为

* `00_verify_bci2a.py`：数据审计——试次数/类别分布/采样率/通道名/会话数/NaN 检查/
  伪迹比例，输出 `outputs/audit_bci2a/{audit.csv,audit.md}`。真实数据缺失时明确
  报告"未找到原始数据，以下为合成数据审计"。
* `01_preprocess_bci2a.py`：滤波+切分+落盘 `data/processed/<dataset>_epochs.npz`。
* `02_build_spd_features.py`：SPD → 会话对齐 → 切空间 → 节点纤维，**按折分别拟合**，
  落盘 `data/processed/<dataset>_fibers_<protocol>.npz`（含每折的 fit 参数来源标注）。
* `03_build_nexus_graph.py`：由训练折构建 A0 与四种 Nexus 关系，落盘 + 可视化数据。
* `10_run_csp_baselines.py`：CSP+LDA、CSP+SVM、FBCSP（自行实现 CSP/FBCSP，
  不依赖 mne；LDA/SVM 用 sklearn，若 sklearn 缺失则自实现 LDA 并跳过 SVM 且明确记录）。
* `11_run_riemann_baselines.py`：MDM（黎曼最小距离均值）、Tangent Space + LDA。
* 两个基线脚本都必须支持 `--protocol within_subject_cross_session|loso`，
  并用 `src/utils/io.write_results` 落长表。

---

## 3. Agent D（模型 / 训练 / 协议运行 / 汇总）名下文件

```
src/models/__init__.py  nexusnet_original.py  fiber_encoder.py  section_head.py  ribnex_mi.py
src/models/baselines_deep.py  baselines_graph.py
src/training/engine.py  cross_session.py  loso.py  few_shot.py
src/evaluation/visualization.py
scripts/12_reproduce_nexusnet.py  20_train_ribnex.py  21_run_cross_session.py
scripts/22_run_loso.py  23_run_few_shot.py  30_run_ablation.py  31_run_robustness.py
scripts/40_run_cross_dataset.py  50_run_glove_demo.py  60_summarize_results.py
tests/test_models.py  tests/test_training.py
```

### 必须导出的签名

```python
# src/models/__init__.py
MODEL_REGISTRY: Dict[str, type]
def build_model(name: str, **kwargs) -> "torch.nn.Module"
def register_model(name): ...   # 装饰器
# 注册名（固定，13 个）—— 只收录 torch 模型：
#   "nexusnet_original", "ribnex_mi", "eegnet", "shallow_convnet", "fbcnet",
#   "atcnet", "eeg_conformer", "gcn", "dgcnn", "braingnn",
#   "riemann_mlp", "riemann_gcn", "riemann_nexusnet"
# 非 torch 的传统基线（CSP/FBCSP/MDM/Tangent+LDA 等）不进 MODEL_REGISTRY，
# 但它们在 results.csv 里的 `model` 字符串同样受 §3b 词表约束。

# 所有模型统一 forward 契约
class BaseMIModel(torch.nn.Module):
    input_kind: str    # "raw" (B,N,T) | "bands" (B,Nb,N,T) | "fiber" (B,N,S,N)
    def forward(self, x, **kw) -> Dict[str, torch.Tensor]
    #   返回 dict，**必含** "logits" (B,K)；可含 "z" (B,d)、"H" (B,N,d)、
    #   "proto_dist" (B,K)、"aux_loss" 标量（模型内部正则，由 engine 直接相加）

# src/models/nexusnet_original.py
class NexusNetOriginal(BaseMIModel):   # input_kind = "raw"
    """严格按原论文复现：Nexus Fusion（spatial/route/neighbor/centrality 四种关系
    真正作用于电极-时间特征）+ 空间卷积 + 深度卷积 + 逐点卷积。
    参数量目标量级 ~3.4K，FLOPs ~0.9M（在 22ch/1000 样本点输入下）。
    禁止用四个普通 Linear 层冒充四种 Nexus 关系。
    在类 docstring 中逐条列出：每个模块的公式、与原论文的对应关系，以及
    任何因原论文描述不全而做出的实现选择（标注 [实现选择]）。"""

# src/models/fiber_encoder.py
class FiberStatEncoder(nn.Module):  # 手工统计版：(B,N,S,N) -> (B,N,d)
class FiberTCNEncoder(nn.Module):   # 小型 TCN / 1D 深度卷积在 Nw 轴上编码 -> (B,N,d)
#   两者都接受 (B,N,S,N) 与 (n_bands, n_windows) 以便 reshape；
#   TCN 版可选 concat 统计量作为辅助特征（use_stats=True）。禁止 Transformer。

# src/models/section_head.py
class CommandSectionHead(nn.Module):
    def __init__(self, dim, n_classes, tau=1.0, metric="euclidean", learnable_tau=True)
    def forward(self, z) -> Dict[str, Tensor]  # logits = -d(z,p_c)/tau, 含 "proto_dist"
    @property
    def prototypes(self) -> Tensor              # (K, d)
def prototype_loss(z, y, prototypes) -> Tensor  # L_proto：同类样本靠近对应命令原型
def base_stability_loss(H, y, **kw) -> Tensor   # L_base：约束共享底空间在不同命令间稳定

# src/models/ribnex_mi.py
class RibNexMI(BaseMIModel):   # input_kind = "fiber"
    def __init__(self, n_channels, n_classes, n_bands, n_windows,
                 base_graph, relations: Dict[str, np.ndarray],
                 fiber_encoder="tcn", d_model=32, use_section_head=True,
                 use_nexus=True, lambda_proto=0.1, lambda_base=0.05, **kw)
    # 消融开关必须全部可从构造参数关闭：use_nexus / use_section_head /
    # fiber_encoder in {"tcn","stat","none"} / relations 子集选择

# src/training/engine.py
@dataclass
class TrainConfig: ...   # epochs, lr, weight_decay, batch_size, patience, device, amp, ...
def train_one_fold(model, data: Dict[str, np.ndarray], cfg: TrainConfig,
                   val_data=None, class_weights=None) -> Dict[str, Any]
def evaluate(model, data, device="cpu") -> Dict[str, Any]   # 返回 y_pred, y_prob, metrics
def count_params(model) -> int
def estimate_flops(model, input_shape) -> int    # 自实现（不依赖 thop/fvcore）
def measure_latency(model, input_shape, n_rep=100) -> Dict[str, float]  # 单试次推理 ms

# src/training/cross_session.py / loso.py / few_shot.py
def run_cross_session(cfg) -> pd.DataFrame     # 内部用 splits.build_folds + engine
def run_loso(cfg) -> pd.DataFrame
def run_few_shot(cfg, shots=(0,5,10,20)) -> pd.DataFrame
# 三者都返回 io.RESULT_COLUMNS 长表 DataFrame（不落盘，由脚本落盘）
```

### Agent D 的关键纪律

* **不要碰 Agent C 的文件。** 你需要 `src/geometry/*`、`src/graph/*`、
  `src/datasets/bci2a.py`、`src/preprocessing/*` 时，按本 SPEC 的签名 `import` 即可。
  这些文件在你工作时可能尚不存在 —— 这是预期的。为了能跑冒烟测试，请在
  `tests/` 里用**你自己写的 monkeypatch/桩**或直接构造随机 `(B,N,S,N)` 张量，
  **不要**在 `src/` 下新建 geometry/graph 的替身实现。
* `31_run_robustness.py` 覆盖：删除 10%/30%/50% 通道、加噪、时间窗偏移、
  功能底图扰动、降低电极数量、重复佩戴空间偏差（用随机空间混合矩阵模拟）。
* `50_run_glove_demo.py`：**纯仿真/串口可选**的概念验证脚本。左手 MI → 手套张开，
  右手 MI → 手套闭合，必须在脚本 header 与日志里显式打印：
  "这是任意控制指令映射，不代表左手想象在生理上等于手套张开；不构成临床康复证据。"
  没有硬件时走 `--dry-run` 模拟并输出时序日志。
* `60_summarize_results.py`：扫描 `outputs/*/results.csv`，输出
  `outputs/summary/{main_table.csv, main_table.tex, ablation.tex, stats.md}`，
  LaTeX 表用 `booktabs`，列为 per-subject + mean±std，并调用
  `src/evaluation/statistics.py` 做 Friedman + Wilcoxon + Holm。
  **若某个实验没有结果，表格里写 `--` 或 `TBD`，绝对不要填任何编造数字。**

---

## 3b. `results.csv` 的 `model` / `metric` 字符串词表（**权威约定**）

论文表格由 `scripts/60_summarize_results.py` 按 `model` 字符串逐格查询长表填充，
因此**这些字符串是论文与代码之间的连接键，写错就等于该格填不出来**。
词表与 `paper/TABLE_INDEX.md` §0.3--§0.5 保持一致；两处冲突时以本节为准。

**传统与几何基线（19 个基线 + 本文，共 20 行）**

| 论文行名 | `model` | 归属 |
|---|---|---|
| CSP + LDA | `csp_lda` | C：`10_run_csp_baselines.py` |
| CSP + SVM | `csp_svm` | C：`10_run_csp_baselines.py` |
| FBCSP | `fbcsp` | C：`10_run_csp_baselines.py` |
| Riemannian MDM | `riemann_mdm` | C：`11_run_riemann_baselines.py` |
| Tangent Space + LDA | `tangent_lda` | C：`11_run_riemann_baselines.py` |
| 纤维统计 + LDA | `fiber_stat_lda` | **C**：`11_run_riemann_baselines.py`（用 `fiber_statistics`） |
| EEGNet | `eegnet` | D |
| ShallowConvNet | `shallow_convnet` | D |
| FBCNet | `fbcnet` | D |
| ATCNet | `atcnet` | D |
| EEG Conformer | `eeg_conformer` | D |
| GCN | `gcn` | D |
| DGCNN | `dgcnn` | D |
| BrainGNN | `braingnn` | D |
| NexusNet（原版） | `nexusnet_original` | D |
| 黎曼特征 + MLP | `riemann_mlp` | D |
| 黎曼特征 + GCN | `riemann_gcn` | D |
| 黎曼节点特征 + NexusNet | `riemann_nexusnet` | D |
| 动态连接统计 + 同一分类器 | `dyn_conn_stats` | **D**：见下 |
| RibNex-MI（完整） | `ribnex_mi` | D |

`dyn_conn_stats` 是 PAPER_BRIEF §6 要求的**关键对照**：把 RibNex-MI 的输入从节点纤维
换成 `src.geometry.fiber.dynamic_connectivity_stats` 的普通动态连接统计量，
**后端分类器保持完全相同**，从而单独隔离"表示"这一个变量。它同时是消融行 `A12`，
落盘时 `model` 用 `dyn_conn_stats`（主结果表）与 `ribnex_mi_A12`（消融表）各记一次。

**消融变体**：统一 `ribnex_mi_<ID>`，ID 与 `tab:ablation` 的 ID 列一致 ——
`ribnex_mi_A0`（等价于 `ribnex_mi`）、`_A1` … `_A12`，另含 `_A5a`/`_A5b`/`_A5c`
（$\alpha$ 敏感性）与 `ribnex_mi_lam1_0`/`ribnex_mi_lam2_0`（损失权重敏感性）。

**`metric` 取值**：分类指标用 `src/evaluation/metrics.py` 的 `METRIC_KEYS`
（`accuracy`、`balanced_accuracy`、`macro_f1`、`kappa`，可选 `nll`）；
效率指标复用同一长表 —— `params`、`flops`、`latency_ms`、`preproc_ms`、`peak_mem_mb`；
统计量 —— `mean_rank`、`delta_acc`、`ci_low`、`ci_high`、`effect_size_r`、
`p_raw`、`p_holm`。

**`protocol` 取值**：与 `src/training/splits.py` 的 `PROTOCOLS` 键一致 ——
`within_subject_cross_session`、`loso`、`few_shot`、`within_session_cv`
（最后一个仅供调试，**不得进入论文表格**）。跨数据集实验用
`cross_dataset_<src>_to_<dst>`，鲁棒性实验用 `robust_<扰动名>`。

## 4. 两个 agent 共同的硬纪律

1. **禁止编造实验数值。** 代码里的默认值、docstring 示例、README 里都不要出现
   "准确率 85.3%"这类看起来像真实结果的数字。冒烟测试打印的合成数据结果必须
   带 `[SYNTHETIC]` 前缀。
2. **禁止数据泄漏。** 任何 `fit` 只能看训练折。所有涉及统计量的类都要有
   `fit`/`transform` 分离，并在 `transform` 里检查 `fit` 是否已调用。
3. **Python 3.9 兼容**，`from __future__ import annotations`，类型注解用 `typing`。
4. 每个模块顶部写中文 docstring 说明数学定义；关键公式用 LaTeX 片段写在 docstring
   里，方便论文 agent 引用。
5. 每个脚本支持 `--config`、`--set`、`--exp-name`、`--seed`、`--device`、`--dry-run`
   （`--dry-run` 用合成数据 + 极小 epoch 数跑通全流程）。
6. 提交前自测：`./.venv/bin/python -m pytest tests/ -q` 与至少一个 `--dry-run` 脚本。
   若 torch 尚未装好，用 `pytest.importorskip("torch")` 跳过，并在报告里说明。
7. 不要 `git commit`（由主 agent 统一提交）。
