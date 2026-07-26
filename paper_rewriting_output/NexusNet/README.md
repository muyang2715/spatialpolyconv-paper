# RibNex-MI

**RibNex-MI：面向跨会话运动想象解码的黎曼纤维 Nexus 网络**
*A Riemannian Fiber-Bundle Nexus Network for Cross-Session Motor Imagery Decoding*

以共享脑功能连接图为**底空间**，以每个电极的多频带黎曼脑电状态为**局部纤维**，
以不同运动想象命令为**全局截面**，再用 NexusNet 聚合多脑区高阶关系，实现跨会话、
跨被试的轻量运动意图解码。公开数据承担主体实验；气动手套与慧创设备只承担外部
概念验证。

> ⚠️ **当前状态：代码与论文骨架阶段。仓库内不含任何真实实验结果。**
> 论文中的所有数值单元格为 `TBD` 占位；代码在无真实数据时回落到合成数据，
> 输出一律带 `[SYNTHETIC]` 前缀。**任何带 `[SYNTHETIC]` 的数字都不得写入论文。**

## 已核实的构建状态

以下均为实际执行验证过的事实，不是预期值。复核命令：`make paper`。

| 项目 | 状态 |
|---|---|
| `paper/main.tex` 编译 | 23 页 A4 双栏，**0 个 LaTeX 错误、0 处 overfull hbox** |
| 引用完整性 | 72 个 `\cite` key / 72 条 `\bibitem`；无未定义引用、无孤立条目、无悬空 `\ref` |
| 结果数值 | 全部为 `TBD`（1005 处）或 `--`（19 处）；**零编造数值** |
| 唯一具体性能数字 | NexusNet 原文的 78.78% / 3.44K / 0.88M，出现 4 处，**每处均标注"原文报告"** |
| 待人工核实的文献 | 6 处 `% TODO: verify` + 3 处 `% NEED-BIB`（卷期/页码未编造） |
| 错误类别名 | 0 处（`握拳`/`张手`/`握物`/`伸展`） |
| 随机 7:3 划分 | 3 处提及，**全部为明确否定** |
| 图件 | Fig1 已生成并嵌入；Fig2 绘制中；Fig3/Fig4 依赖训练好的模型，须实验后生成 |
| 环境 | Python 3.9.6 arm64；torch 2.8.0（MPS 可用，无 CUDA）；mne 1.8.0；pyriemann 0.11 |

## 快速开始

```bash
./.venv/bin/python -m pytest tests/ -q
```

```bash
./.venv/bin/python scripts/00_verify_bci2a.py --dry-run
```

## 文档

| 文件 | 内容 |
|---|---|
| `SPEC.md` | 代码接口契约：张量形状、模块签名、结果落盘格式 |
| `PAPER_BRIEF.md` | 论文写作纲要、数据集事实、十条必须避免的错误 |
| `paper/FIGURE_SPECS.md` | 每张插图的绘制规格 |
| `paper/TABLE_INDEX.md` | 每张表由哪个脚本 / 哪个 `results.csv` 填充 |
| `paper/BIB_KEYS.md` | 全篇 `\cite` key 清单 |

## 数据集（事实，不得写错）

* **BCIC-IV-2a** —— 9 名被试，22 通道 EEG，250 Hz，两次不同日期的会话。四类为
  **左手 / 右手 / 双脚 / 舌部运动想象**。⚠️ 不是握拳、张手、伸展、握物。
* **Shin hBCI** —— 29 名健康被试同步 EEG+NIRS；公开预处理版本 30 通道、200 Hz。
  本项目只用其 EEG 部分做左/右手二分类。
* **HEFMI-ICH** —— 17 名健康被试 + 20 名脑出血患者；左/右手 MI；32 通道 EEG、
  90 通道 fNIRS（慧创 NirScan）；EEG 256 Hz、fNIRS 11 Hz。本项目只用其 EEG 部分
  作临床外部验证。

原始数据放在 `data/raw/<dataset>/`，不纳入版本控制。

## 评估协议

主结果是**被试内跨会话**（session 1 训练 → session 2 测试）。
**不使用随机 7:3 划分作为主结果。** 所有标准化、黎曼参考均值、功能连接底图与
特征选择只能用训练折拟合——这一约束由 `src/training/splits.py`（唯一划分入口）
与各几何模块的 `fit`/`transform` 分离共同保证。

其余协议：跨被试 LOSO、少样本新被试适配（0/5/10/20 shot）、跨数据集、鲁棒性。

## 目录

```
configs/     实验配置（YAML，支持 _base_ 继承与 --set 覆盖）
data/        raw / interim / processed（不入库）
src/utils/   配置、随机种子、结果落盘
src/datasets/    数据读取器 + 合成数据发生器
src/preprocessing/  滤波、试次切分、伪迹
src/geometry/    协方差、黎曼均值、切空间、会话重心化、节点纤维
src/graph/       物理图、功能图、Nexus 四种关系
src/models/      NexusNet 复现、纤维编码器、命令截面头、RibNex-MI、各类基线
src/training/    训练引擎、协议运行器、折划分
src/evaluation/  指标、统计检验、可视化
scripts/     编号脚本（00-03 数据/特征，10-12 基线，20-23 主实验，30-31 消融/鲁棒，40 跨数据集，50 手套，60 汇总）
outputs/     每个实验一个子目录，含 results.csv / config.yaml / run_meta.json
paper/       LaTeX 片段与合并后的 main.tex
```

## 气动手套演示的边界

左手 MI → 手套张开、右手 MI → 手套闭合是**任意控制指令映射**，不代表左手想象在
生理上等于手套张开。该演示**不构成临床康复有效性证据**，也不是算法成立的必要条件。
