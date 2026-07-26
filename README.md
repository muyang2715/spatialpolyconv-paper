# SpatialPolyConv：面向小样本多光谱积雪覆盖分割的空间保持型多项式卷积网络

本仓库存放论文《面向小样本多光谱积雪覆盖分割的空间保持型多项式卷积网络》（SpatialPolyConv）的 LaTeX 源文件、图表与改写流水线产物。

## 论文简介

积雪覆盖制图服务于气候分析、水资源管理与灾害预警，但像素级分割面临三重困难：标注样本稀少、积雪与云/冰/阴影/高反射地物光谱混淆、以及模型决策缺乏结构解释。**SpatialPolyConv** 在重叠局部窗口内构造阶次化多项式交互（一阶光谱证据、二阶光谱–空间共现、低秩三线性高阶耦合），并通过 `unfold`/`fold` 保持空间对齐，从而在小样本条件下提供局部、阶次可分析且空间对齐的建模方式。

主要实验结论：

- **第一数据集**（107 样本、10 通道无特征工程、10 折交叉验证）：平均 F1 = 0.9712 ± 0.0061，在所比较基线中最高。
- **消融**：移除第三层因子化三线性分支后 F1 下降 1.87 个百分点。
- **SnowCoverage**（6 波段、场景互斥协议）：F1 = 0.9691 ± 0.0294、Recall = 0.9963，作为跨场景验证单独报告。

## 目录结构

```
.
├── README.md
├── .gitignore
└── paper_rewriting_output/
    ├── SpatialPolyConv/          # 主稿工作目录
    │   ├── main_revision.tex     # 最新修订稿（推荐从此文件编译）
    │   ├── main.tex              # 早期版本
    │   ├── .latexmkrc            # latexmk 配置（XeLaTeX）
    │   ├── figures/              # 图表（pdf / png / svg）
    │   └── full_text.txt         # 论文纯文本
    ├── final_paper/              # IEEEtran 排版版本与 docx 导出
    └── *.md, *.json              # 改写流水线的中间产物与配置
```

## 编译方法

论文使用 `ctex` 宏包排版中文，需以 **XeLaTeX** 编译。仓库已提供 `.latexmkrc`。

```bash
cd paper_rewriting_output/SpatialPolyConv
latexmk main_revision.tex
```

若不使用 `latexmk`，可直接调用 XeLaTeX（运行两次以解析交叉引用）：

```bash
cd paper_rewriting_output/SpatialPolyConv
xelatex -interaction=nonstopmode main_revision.tex
xelatex -interaction=nonstopmode main_revision.tex
```

> 依赖：TeX 发行版（TeX Live / MacTeX）及中文字体。LaTeX 编译产生的中间文件（`.aux`、`.log`、`.synctex.gz` 等）已在 `.gitignore` 中忽略。

## 状态

当前主稿为 `main_revision.tex`（修订稿）。仓库为私有，仅供作者与协作者使用。
