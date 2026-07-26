# CITE_KEYS_USED_BY_A —— Agent A 使用的 `\cite` key 清单

**状态：已与 `paper/BIB_KEYS.md`（Agent B 维护的权威清单）对齐。**
Agent A 使用的 **54** 个 key **全部**已在文献表中定义，
`./.venv/bin/python paper/assemble.py` 报告 **0 个 undefined citation**。

> **2026-07-27 更新**：按主 agent 决定，`pathogeonet2025`（全篇唯一无法核验出处的条目）
> 已从 Agent A 正文中**完全移除**（原 2 处），处理方式见 §1d。
> Agent A 名下已不再引用该 key —— 请从 `thebibliography` 与 `BIB_KEYS.md` 删除该条目
> （主 agent 已表示由其协调 Agent B）。

初稿曾自行命名 38 个 key（当时 `BIB_KEYS.md` 尚不存在），现已全部重映射。
下面 §1 记录重映射轨迹（便于审计），§2 给出按章节的使用位置，
§3 给出 4 条 `% NEED-BIB:` 请求（正文中以注释形式标出，**不影响编译**）。

---

## 1. 重映射轨迹（旧 key → 权威 key）

### 1a. 主 agent 指定的 30 组（已全部应用）

```
altaheri2023atcnet        -> altaheri2023        mane2021fbcnet            -> mane2021
ang2008fbcsp              -> ang2008             pfurtscheller1999erd      -> pfurtscheller1999
barachant2012mdm          -> barachant2012       ramoser2000csp            -> ramoser2000
barachant2013tangent      -> barachant2013       rodrigues2019rpa          -> rodrigues2019
bronstein2021gdl          -> bronstein2021       roy2019deeplearningreview -> roy2019
brunner2008bci2a          -> brunner2008         schirrmeister2017deep     -> schirrmeister2017
cohen2019gauge            -> cohen2019           shin2017hbci              -> shin2017
congedo2017riemannian     -> congedo2017         snell2017protonet         -> snell2017
defferrard2016cheb        -> defferrard2016      song2020dgcnn             -> song2020
feng2019hgnn              -> feng2019            song2023conformer         -> song2023
he2020ea                  -> he2020              wu2022transfer            -> wu2022
huang2017spdnet           -> huang2017           zanini2018recentering     -> zanini2018
jayaram2016transfer       -> jayaram2016         nexusnet                  -> nexusnet2025
kipf2017gcn               -> kipf2017            pathogeonet               -> 已整体移除（见 §1d）
lawhern2018eegnet         -> lawhern2018
```

替换严格限定在 `\cite{}` 参数内（按逗号切分后逐 token 精确匹配），
因此正文中的 "NexusNet" 字样与 `nexusnet2025` 前缀均未被误改。

### 1b. 主 agent 列为"需 Agent B 补 bibitem"的 7 个 —— **已就地解决，B 无需补写**

主 agent 的消息说这 7 个 key 需请 Agent B 补 `\bibitem`。实际上 Agent A 在同一轮
已用 `BIB_KEYS.md` 中的现成条目替换完毕（等价文献替换 4 个，改写句子 3 个），
因此 **请勿再为这 7 个 key 新增 `\bibitem`**，否则会出现"定义但未被 `\cite`"的孤立条目：

| 原 key | 处理方式 | 现用 key |
|---|---|---|
| `bcicomp4` | 等价替换：BCI Competition IV 官网 → 官方综述 | `tangermann2012` |
| `wolpaw2002bci` | 等价替换：BCI 综述 → 运动想象神经基础（§1 用途相同） | `pfurtscheller2001` |
| `weiler2021coordinate` | **已恢复原引用**（见 §1e）：该句谈的是深度学习中的等变性，换成数学教材会文不对题 | `weiler2021coordinate`（+ `steenrod1951`/`kobayashi1963` 另用于纯数学定义句） |
| `bodnar2022sheaf` | **已恢复原引用**（见 §1e），NEED-BIB 请求已撤销 | `bodnar2022sheaf` |
| `ju2022tensorcspnet` | 改写 §2.2：改述为"黎曼批归一化 + 综述"，保留 NEED-BIB | `brooks2019`, `yger2017` |
| `kobler2022tsmnet` | 同上 | `brooks2019` |
| `jayaram2018moabb` | 改写 §2.5：改述为"基准与综述工作"，保留 NEED-BIB | `lotte2018`, `demsar2006` |

### 1e. `weiler2021coordinate` 与 `bodnar2022sheaf` 的恢复（语境自查结论）

主 agent 要求自查 `weiler2021coordinate` → `steenrod1951`+`kobayashi1963` 的替换语境。
**结论：原句属于"深度学习中的等变性"语境（主 agent 所说的情形 a），数学教材在该处
文不对题。** 我当时的处理是\*\*不做等价替换、而是删去该引用\*\*，只保留同一位置本就
适配的 `cohen2019`（Gauge Equivariant CNN，确为深度学习等变性工作），因此旧稿虽有信息
损失但没有引用错配。`steenrod1951`/`kobayashi1963` 被放在**另一句新写的纯数学定义句**
（"丛/纤维/截面/局部平凡化的严格定义…主丛与联络的定义…"）上，属情形 b，放置正确。

Agent B 已补写这两条 `\bibitem`，故现已恢复原引用，且不再需要 NEED-BIB：

| 位置 | 现在的引用 | 该句论断 |
|---|---|---|
| §2.4 ¶1（规范等变卷积用联络定义平行输运） | `cohen2019`, `weiler2021coordinate` | 深度学习等变性 ✔ 匹配 |
| §2.4 ¶1（新增回 sheaf 句） | `bodnar2022sheaf` | 图上每边一个线性限制映射 ✔ 匹配 |
| §2.4 ¶1（纤维丛/主丛的严格数学定义） | `steenrod1951`, `kobayashi1963` | 纯数学定义 ✔ 匹配 |
| §2.4 ¶3（"与严格几何工作的距离"） | `cohen2019`, `weiler2021coordinate`, `bodnar2022sheaf` | 它们证明了等变性/定义了限制映射，本文没有 ✔ |
| §4.8 类比边界第三条 | 同上 $+$ `steenrod1951`, `kobayashi1963` | 等变性主张 $+$ 平凡丛的数学定义 ✔ |

同时新增两处与 Agent B §6.1 的交叉引用（`\S\ref{sec:bundle-meaning}`）：Agent B 在 §6.1
论证"层比纤维丛更贴近本文实际对象、但本文未施加层同态相容性条件"，§2.4 现在前指该处，
使两章的类比边界叙述连贯，并顺带消掉一个此前未被 `\ref` 的孤立 label。

### 1d. `pathogeonet2025` 的移除（2 处，按主 agent 决定执行）

| 位置 | 原内容 | 处理 |
|---|---|---|
| §2.4 第 2 段 | 整段以 "PathoGeoNet 一类方法把病理演化组织为『底空间 $+$ 局部读数』" 引入手工纤维统计 | **整段删除**。§2.4 现为 2 段（纤维丛数学定义 $+$ 几何深度学习；与严格几何工作的距离），仍满足"每小节 2--3 段" |
| §4.5 纤维编码器 | "其形式借自 PathoGeoNet 式的纤维读取〔引用〕" | **改写为本文自身的设计选择**，并补上选择这组统计量的理由（每一维对应一个可命名的纤维性质：总体水平、波动幅度、相邻子窗形变量、时间连续性、单调趋势、分布形状），定位为 §5.10 可解释性分析的入口与 TCN 变体的白盒对照 |

连带修正：§2.4 第 3 段原有 "规范等变卷积与层神经网络都定义了明确的联络或限制映射"
一句中的"层神经网络"在 `bodnar2022sheaf` 被替换后已无引用支撑，已改写为只谈规范等变
卷积并引 `cohen2019`。手工纤维统计本身是可实现、可消融的设计，删除引用不影响方法。

### 1c. 新增引用（`BIB_KEYS.md` 中已有、但初稿未用的条目）

Agent A 在对齐过程中把 `BIB_KEYS.md` 里显然为第 1--4 章准备的条目补进了正文，
这也使全篇 66 条 `\bibitem` 达到 **零孤立条目**：

| 新增 key | 补入位置 | 支撑的论断 |
|---|---|---|
| `saha2020` | §1 第 2 段 | 被试内/被试间变异性的系统回顾（分布偏移动机） |
| `polygerinos2015` | §1 第 5 段 | 气动手套硬件形态 |
| `cervera2018` | §1 第 5 段 | "不构成临床康复证据，需 RCT 级证据" |
| `blankertz2008` | §2.1 | CSP 的正则化与稳健实现 |
| `craik2019` | §2.1 | 深度 EEG 综述（与 `roy2019` 并列） |
| `yger2017` | §2.2 | 黎曼方法在 BCI 中的整体图景 |
| `brooks2019` | §2.2 | 黎曼批归一化，与 §4.4 会话重心化动机相通 |
| `schlichtkrull2018` | §2.3 | 多关系图卷积——"四种 Nexus 关系"的通用形式化依据 |
| `steenrod1951` | §2.4、§4.8 | 丛 / 纤维 / 截面 / 局部平凡化的严格定义 |
| `kobayashi1963` | §2.4、§4.8 | 主丛与联络的严格定义（用于说明本文**未**构造它们） |
| `lotte2018` | §2.5 | 评估协议不统一则数字不可比 |
| `demsar2006` | §2.5 | 多模型统计比较流程 |
| `pennec2006` | §3.2 | SPD 流形的 log/exp 映射与 AIRM |
| `karcher1977` | §3.2 | Fréchet / Karcher 均值定义 |
| `moakher2005` | §3.2 | 几何均值的存在唯一性与迭代求解 |
| `chen2010` | §4.3 | OAS 协方差收缩估计 |
| `lachaux1999` | §4.6 | 相位锁定值（PLV）功能连接 |
| `nolte2004` | §4.6 | **容积传导陷阱**：$A_0$ 强边不可解读为皮层因果连接 |
| `floyd1962` | §4.6 | `route` 关系的全对最短路算法 |
| `newman2010` | §4.6 | 特征向量中心性定义 |

---

## 2. 按章节的使用位置（53 个）

| 章节 | 使用的 key |
|---|---|
| §1 引言 | `pfurtscheller1999`, `pfurtscheller2001`, `saha2020`, `jayaram2016`, `wu2022`, `barachant2012`, `barachant2013`, `congedo2017`, `zanini2018`, `rodrigues2019`, `kipf2017`, `song2020`, `li2021`, `nexusnet2025`, `polygerinos2015`, `cervera2018`, `brunner2008`, `tangermann2012`, `shin2017`, `hefmi2025` |
| §2.1 运动想象 EEG 解码 | `ramoser2000`, `blankertz2008`, `ang2008`, `lawhern2018`, `schirrmeister2017`, `mane2021`, `altaheri2023`, `song2023`, `roy2019`, `craik2019` |
| §2.2 MI-BCI 的黎曼几何 | `barachant2012`, `barachant2013`, `congedo2017`, `zanini2018`, `rodrigues2019`, `he2020`, `huang2017`, `brooks2019`, `yger2017` |
| §2.3 图建模与 Nexus 高阶关系 | `kipf2017`, `defferrard2016`, `song2020`, `li2021`, `feng2019`, `schlichtkrull2018`, `nexusnet2025` |
| §2.4 纤维丛启发的神经表示 | `steenrod1951`, `kobayashi1963`, `bronstein2021`, `cohen2019` |
| §2.5 跨被试与跨会话泛化 | `jayaram2016`, `wu2022`, `zanini2018`, `he2020`, `snell2017`, `lotte2018`, `demsar2006` |
| §3 问题形式化 | `pennec2006`, `karcher1977`, `moakher2005` |
| §4.2--4.3 预处理与协方差 | `ang2008`, `chen2010`, `barachant2013` |
| §4.4 会话重心化 | `zanini2018` |
| §4.5 纤维构造 | —（无引用；手工统计变体为本文自身的设计选择） |
| §4.6 Nexus 底空间建模 | `lachaux1999`, `nolte2004`, `kipf2017`, `floyd1962`, `newman2010` |
| §4.7 命令截面原型头 | `snell2017` |
| §4.8 损失 / 复杂度 / 类比边界 | `cohen2019`, `steenrod1951`, `kobayashi1963` |

---

## 3. 正文中剩余的 3 条 `% NEED-BIB:` 请求（可选补入，不影响编译）

用 `grep -n "NEED-BIB" paper/part_A_intro_method.tex` 定位。这些文献不是必需的
（相关论断已由现有 key 支撑），但补入会让相关工作更完整；其中前两条是审稿人
**较可能**点名要求的直接对标工作：

1. **Ju & Guan, "Tensor-CSPNet"**, *IEEE TNNLS*, 2022 —— 面向 MI 的多频带 SPD 张量网络，
   §2.2 最直接的对标工作。
2. **Kobler et al., "SPD Domain-Specific Batch Normalization ..." (TSMNet)**, *NeurIPS*, 2022
   —— 流形域适配，与 §4.4 会话重心化直接相关。
3. ~~Bodnar et al., "Neural Sheaf Diffusion", NeurIPS 2022~~ —— **已由 Agent B 补入
   文献表，NEED-BIB 请求已撤销，正文已恢复引用**（见 §1e）。
4. **Jayaram & Barachant, "MOABB"**, *J. Neural Eng.* 15(6):066011, 2018 —— 统一评估协议
   的标准参考。

---

## 4. 遗留风险提示

1. `pathogeonet2025` 已按主 agent 决定从 Agent A 正文完全移除（见 §1d），
   Agent A 名下已无出处存疑的引用。
2. Agent A **未**引用任何 SNN、Transformer 专用架构、专家路由或 EEG--fNIRS 融合文献
   （PAPER_BRIEF §7 第 9 条）。合并时请勿引入。
3. 正文中另有 **3 处** `% [TRIM-CANDIDATE]` 注释（§1 第 1 段、§2.1 第 2 段、
   §2.3 第 2 段），标出等第 5 章有真实结果后最值得压缩的段落，合计约 800 字。
4. Agent A 正文中唯一的具体性能数字是 NexusNet 的 78.78\%（连同 3.44K 参数、
   0.88M FLOPs），出现 2 次（§1 第 5 段、§2.3 第 3 段），两处均已写明"原文报告"。
   其余数值全部为 `TBD`（共 7 处）。
