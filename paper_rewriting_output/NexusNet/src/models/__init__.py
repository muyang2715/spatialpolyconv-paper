"""模型注册表与统一 forward 契约。

本包内所有模型都继承 :class:`BaseMIModel`，遵守同一份契约：

* ``input_kind`` 声明模型期望的输入张量种类（训练引擎据此决定喂哪个张量）：

  =============  ==========================  ==========================
  ``input_kind``  张量形状                    含义
  =============  ==========================  ==========================
  ``"raw"``      ``(B, N, T)``               原始（已带通/未带通）试次
  ``"bands"``    ``(B, Nb, N, T)``           多频带滤波后的试次
  ``"fiber"``    ``(B, N, S, N)``            节点纤维，``S = Nb*Nw``
  =============  ==========================  ==========================

* ``forward(x, **kw) -> Dict[str, Tensor]``，**必含** ``"logits"`` ``(B,K)``；
  可含 ``"z"`` ``(B,d)``、``"H"`` ``(B,N,d)``、``"proto_dist"`` ``(B,K)``、
  ``"aux_loss"``（标量，模型内部正则项，由 :mod:`src.training.engine` 直接加到总损失）。

* 训练时引擎会以关键字参数把标签传进来（``model(x, y=y)``），需要标签才能算的
  正则项（原型损失、底空间稳定性损失）在 ``y is None`` 时必须退化为 0。
  因此所有模型的 ``forward`` 都要接受 ``**kw`` 并忽略不认识的键。

* 所有输入张量统一 **float32**（MPS 不支持 float64）。

形状约定见 ``SPEC.md`` §1，任何地方不得偏离。

节点算子的统一记号
------------------

Nexus 关系（由 :func:`src.graph.nexus_relations.nexus_relations` 提供）是作用在
**节点轴**上的线性算子。设 :math:`M\\in\\mathbb{R}^{N\\times N}`，输入张量
:math:`X` 的倒数第二个轴为节点轴，则

.. math::
    (M \\ast X)[\\dots, i, k] = \\sum_{j} M_{ij} X[\\dots, j, k]

对 ``spatial/route/neighbor`` 三种关系 :math:`M` 是矩阵；对 ``centrality``
是向量 :math:`c\\in\\mathbb{R}^N`，统一转成对角矩阵 :math:`\\mathrm{diag}(c)`
后使用（等价于按节点重要性缩放）。

⚠️ 严禁用四个普通 ``nn.Linear``（作用在特征轴上）冒充这四种关系——它们必须是
作用在**节点轴**上的矩阵算子。
"""
from __future__ import annotations

import inspect
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "BaseMIModel",
    "MODEL_REGISTRY",
    "RELATION_KEYS",
    "build_model",
    "register_model",
    "get_input_kind",
    "node_mix",
    "sym_normalize_adj",
    "relations_to_operators",
    "default_relations",
]

#: 四种 Nexus 关系的固定顺序（与 ``src/graph/nexus_relations.py`` 的键一致）
RELATION_KEYS = ["spatial", "route", "neighbor", "centrality"]

#: 名字 -> 模型类。注册名固定，见 ``SPEC.md`` §3。
MODEL_REGISTRY: Dict[str, type] = {}


# ====================================================================== 基类
class BaseMIModel(nn.Module):
    """所有 MI 解码模型的基类，只负责声明契约。

    子类必须

    1. 设置类属性 ``input_kind`` ∈ ``{"raw", "bands", "fiber"}``；
    2. 实现 ``forward(x, **kw) -> Dict[str, Tensor]``，返回值必含 ``"logits"``；
    3. 接受并忽略不认识的关键字参数（引擎会传 ``y=``）。
    """

    input_kind: str = "raw"

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:  # pragma: no cover
        raise NotImplementedError

    # ---------------------------------------------------------------- 便利方法
    def zero_aux(self, ref: torch.Tensor) -> torch.Tensor:
        """返回与 ``ref`` 同 dtype/device 的标量 0，用于 ``aux_loss`` 占位。"""
        return torch.zeros((), dtype=ref.dtype, device=ref.device)

    def expected_input_shape(self, **dims) -> Sequence[int]:
        """按 ``input_kind`` 给出单试次输入形状（不含 batch 轴），供 FLOPs 估算用。

        ``dims`` 可给 ``n_channels`` / ``n_times`` / ``n_bands`` / ``n_windows`` /
        ``fiber_dim``；缺省时读取模型自身同名属性。``fiber`` 的最后一维默认等于
        :math:`N`，但特征侧消融可能不同（见 ``RibNexMI`` 的 ``fiber_dim``）。
        """
        n = int(dims.get("n_channels", getattr(self, "n_channels", 22)))
        t = int(dims.get("n_times", getattr(self, "n_times", 1000)))
        nb = int(dims.get("n_bands", getattr(self, "n_bands", 4)))
        nw = int(dims.get("n_windows", getattr(self, "n_windows", 3)))
        nf = int(dims.get("fiber_dim", getattr(self, "fiber_dim", n)))
        if self.input_kind == "raw":
            return (n, t)
        if self.input_kind == "bands":
            return (nb, n, t)
        if self.input_kind == "fiber":
            return (n, nb * nw, nf)
        raise ValueError("未知 input_kind=%r" % self.input_kind)


# ====================================================================== 注册表
def register_model(name: str):
    """类装饰器：把模型类登记到 :data:`MODEL_REGISTRY`。"""

    def _wrap(cls: type) -> type:
        if name in MODEL_REGISTRY and MODEL_REGISTRY[name] is not cls:
            raise KeyError("模型名 %r 已被 %s 占用" % (name, MODEL_REGISTRY[name]))
        MODEL_REGISTRY[name] = cls
        cls.registry_name = name  # type: ignore[attr-defined]
        return cls

    return _wrap


def build_model(name: str, **kwargs) -> "nn.Module":
    """按注册名构建模型。

    不同模型的构造签名不同（例如只有 ``RibNexMI`` 需要 ``relations``），因此这里
    做一次**签名过滤**：若目标类的 ``__init__`` 没有 ``**kwargs``，多余的键会被
    丢掉并记录在 ``model._dropped_kwargs`` 里（便于排查配置写错）。
    """
    if name not in MODEL_REGISTRY:
        raise KeyError("未知模型 %r，可选 %s" % (name, sorted(MODEL_REGISTRY)))
    cls = MODEL_REGISTRY[name]
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        use, dropped = dict(kwargs), {}
    else:
        allowed = set(sig.parameters) - {"self"}
        use = {k: v for k, v in kwargs.items() if k in allowed}
        dropped = {k: v for k, v in kwargs.items() if k not in allowed}
    model = cls(**use)
    model._dropped_kwargs = sorted(dropped)  # type: ignore[attr-defined]
    return model


def get_input_kind(name: str) -> str:
    """查询某个注册名的 ``input_kind``（不实例化）。"""
    if name not in MODEL_REGISTRY:
        raise KeyError("未知模型 %r" % name)
    return getattr(MODEL_REGISTRY[name], "input_kind", "raw")


# ====================================================================== 图算子工具
def sym_normalize_adj(A: np.ndarray, add_self_loop: bool = True,
                      eps: float = 1e-8) -> np.ndarray:
    r"""对称归一化邻接矩阵 :math:`\tilde{A}=D^{-1/2}(A+I)D^{-1/2}`。

    ``add_self_loop=False`` 时不加单位矩阵。返回 float32。
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("邻接矩阵应为方阵，收到 %s" % (A.shape,))
    A = 0.5 * (A + A.T)
    if add_self_loop:
        A = A + np.eye(A.shape[0])
    d = A.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(d, eps))
    return (A * dinv[:, None] * dinv[None, :]).astype(np.float32)


def node_mix(M: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    r"""在**倒数第二个轴**（节点轴）上应用线性算子 :math:`M`。

    支持 ``x`` 为 ``(B,N,d)``、``(B,C,N,T)``、``(B,N,T)`` 等任意形状，只要节点轴
    是 ``x.shape[-2]``。等价于 :math:`(M\ast x)[\dots,i,k]=\sum_j M_{ij}x[\dots,j,k]`。
    """
    return torch.einsum("ij,...jk->...ik", M, x)


def relations_to_operators(relations: Optional[Dict[str, np.ndarray]],
                           n_nodes: int,
                           subset: Optional[Sequence[str]] = None,
                           ) -> "OrderedDict[str, np.ndarray]":
    """把 Nexus 关系字典规范化成 ``{name: (N,N) float32}`` 的有序字典。

    * ``centrality`` 是 ``(N,)`` 向量，转成 ``diag(c)``；
    * 只保留 :data:`RELATION_KEYS` 中出现且被 ``subset`` 选中的键（子集消融）；
    * ``relations=None`` 时回退到 :func:`default_relations`（**仅供冒烟测试**）。
    """
    if relations is None:
        relations = default_relations(n_nodes)
    keys = [k for k in RELATION_KEYS if k in relations]
    if subset is not None:
        keys = [k for k in keys if k in set(subset)]
    if not keys:
        raise ValueError("relations 子集为空；至少需要一种关系（可选 %s）" % RELATION_KEYS)
    out: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for k in keys:
        M = np.asarray(relations[k], dtype=np.float64)
        if M.ndim == 1:
            if M.shape[0] != n_nodes:
                raise ValueError("关系 %r 向量长度 %d != N=%d" % (k, M.shape[0], n_nodes))
            M = np.diag(M)
        elif M.shape != (n_nodes, n_nodes):
            raise ValueError("关系 %r 形状 %s != (%d,%d)" % (k, M.shape, n_nodes, n_nodes))
        out[k] = M.astype(np.float32)
    return out


def default_relations(n_nodes: int) -> Dict[str, np.ndarray]:
    """无外部底图时的**回退**关系集合，仅用于单元测试与形状冒烟。

    构造方式：以全连通等权图（去自环）为 :math:`A_0`，
    ``spatial`` = 对称归一化 :math:`A_0`，``route`` = :math:`\\tilde{A}_0^2`
    （二阶可达性，作为最短路核的粗糙代理），``neighbor`` = 带自环的对称归一化，
    ``centrality`` = 全 1（度均匀）。

    **注意**：这不是论文实验配置——真实实验必须用
    :func:`src.graph.nexus_relations.nexus_relations` 由训练折的 :math:`A_0` 导出。
    """
    A0 = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
    sp = sym_normalize_adj(A0, add_self_loop=False)
    nb = sym_normalize_adj(A0, add_self_loop=True)
    return {
        "spatial": sp,
        "route": (nb @ nb).astype(np.float32),
        "neighbor": nb,
        "centrality": np.ones(n_nodes, dtype=np.float32),
    }


# ====================================================================== 子模块导入
# 放在文件末尾：子模块会 ``from src.models import BaseMIModel, register_model``，
# 此时这些名字已定义，循环导入安全。
from . import fiber_encoder  # noqa: E402,F401
from . import section_head  # noqa: E402,F401
from . import nexusnet_original  # noqa: E402,F401
from . import ribnex_mi  # noqa: E402,F401
from . import baselines_deep  # noqa: E402,F401
from . import baselines_graph  # noqa: E402,F401
