#!/usr/bin/env python
"""黎曼传统基线：MDM、Tangent Space + LDA、纤维统计 + LDA。

落盘的 ``model`` 字符串严格按 SPEC §3b 词表：
``riemann_mdm`` / ``tangent_lda`` / ``fiber_stat_lda``。

MDM（Minimum Distance to Mean，Barachant et al. 2012）
-----------------------------------------------------
在**训练折**上对每个类求 Karcher 均值 $M_c=\\mathfrak{G}(\\{C_i:y_i=c\\})$，
测试时取测地距离最近的类：

.. math::
   \\hat y = \\arg\\min_c \\delta_R(C, M_c),\\qquad
   \\delta_R(A,B)=\\|\\log(A^{-1/2}BA^{-1/2})\\|_F .

多频带多子窗时，对每个 $(b,m)$ 独立算距离再求和（等价于在乘积流形
$\\prod_{b,m}\\mathcal{S}_{++}^N$ 上用可加度量）：
$\\hat y=\\arg\\min_c\\sum_{b,m}\\delta_R^2(C^{b,m},M_c^{b,m})$。
"软概率"用 $\\mathrm{softmax}(-d_c^2/\\tau)$（$\\tau$ = 距离平方的中位数），
仅供 ``nll`` 指标参考，不影响 argmax 预测。

Tangent Space + LDA（Barachant et al. 2013）
-------------------------------------------
用 :class:`~src.geometry.tangent_space.TangentSpaceMapper` 把 SPD 映射到
切空间，再 **全局向量化**（上三角、非对角元乘 $\\sqrt2$）后接收缩 LDA。
这正是本文要对照的「全局切空间向量」做法 —— 它把整个矩阵拉平成一个向量，
丢掉了节点结构（PAPER_BRIEF H1 的对照）。

纤维统计 + LDA（``fiber_stat_lda``）
-----------------------------------
用 :func:`~src.geometry.fiber.build_node_fibers` 得到节点纤维
``(B,N,S,N)``，再用 :func:`~src.geometry.fiber.fiber_statistics` 做**手工纤维
读取**得到 ``(B,N,D_stat)``，展平成 ``(B, N*D_stat)`` 后接同一个收缩 LDA。

它的作用是**隔离"手工纤维统计量本身有多强"**：如果它已经接近完整
RibNex-MI，就说明 TCN 纤维编码器与 Nexus 后端没有带来实质增益。
与 ``tangent_lda`` 的关键区别是**保留了节点轴**（每个电极有自己的描述子），
因此它同时也是 H1（节点级黎曼表示优于全局向量化）的一个无学习对照。

所有黎曼均值、切空间参考点、LDA 参数**只用 ``fold.train``**。会话重心化
按 config 的 ``geometry.align_level`` 执行（其 transductive 边界见
``src/geometry/session_alignment.py``）。

用法::

    python scripts/11_run_riemann_baselines.py --config configs/bci2a_riemann.yaml \\
        --protocol within_subject_cross_session
    python scripts/11_run_riemann_baselines.py --dry-run
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                                # noqa: E402

_v = import_module("00_verify_bci2a")
_p = import_module("01_preprocess_bci2a")
_s = import_module("02_build_spd_features")
_c = import_module("10_run_csp_baselines")
build_parser, load_cfg, load_bundle, tag = (_v.build_parser, _v.load_cfg,
                                           _v.load_bundle, _v.tag)
preprocess_bundle, make_folds = _p.preprocess_bundle, _s.make_folds
make_classifier, _fit_predict = _c.make_classifier, _c._fit_predict
train_only_pca = _c.train_only_pca

from src.evaluation.metrics import compute_metrics                 # noqa: E402
from src.geometry.covariance import trial_covariance               # noqa: E402
from src.geometry.fiber import (build_node_fibers, fiber_stat_dim,  # noqa: E402
                                fiber_statistics)
from src.geometry.riemann_mean import invsqrtm_spd, logm_spd, riemannian_mean  # noqa: E402
from src.geometry.session_alignment import RiemannianSessionRecentering  # noqa: E402
from src.geometry.tangent_space import TangentSpaceMapper, vectorize_tangent  # noqa: E402
from src.utils.config import get                                   # noqa: E402
from src.utils.io import (records_to_long, write_config_snapshot,   # noqa: E402
                          write_results, write_run_meta)

__all__ = ["MDM", "main"]


def _pca_note(dim: int, pca_dim: Optional[int]) -> str:
    if pca_dim is not None and dim > int(pca_dim):
        return "，训练折内 PCA 降至 <=%d" % int(pca_dim)
    return ""


class MDM:
    """乘积流形上的最小距离均值分类器（自实现，不依赖 pyriemann）。"""

    def __init__(self, metric: str = "riemann", tol: float = 1e-8,
                 max_iter: int = 100):
        self.metric = metric
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.means_: Optional[np.ndarray] = None    # (K,Nb,Nw,N,N)
        self.classes_: Optional[np.ndarray] = None

    def fit(self, C: np.ndarray, y: np.ndarray) -> "MDM":
        """``C``: ``(B,Nb,Nw,N,N)`` **训练折** SPD，``y``: ``(B,)``。"""
        C = np.asarray(C, dtype=np.float64)
        y = np.asarray(y).reshape(-1)
        self.classes_ = np.unique(y)
        nb, nw, n = C.shape[1], C.shape[2], C.shape[3]
        means = np.empty((self.classes_.size, nb, nw, n, n), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for ci, c in enumerate(self.classes_):
                sub = C[y == c]
                for jb in range(nb):
                    for jw in range(nw):
                        means[ci, jb, jw] = riemannian_mean(
                            sub[:, jb, jw], metric=self.metric,
                            tol=self.tol, max_iter=self.max_iter)
        self.means_ = means
        return self

    def _sq_distances(self, C: np.ndarray) -> np.ndarray:
        """``(B,Nb,Nw,N,N)`` -> ``(B,K)`` 累加的平方测地距离。

        用批量白化实现：$\\delta_R^2(C,M)=\\|\\log(M^{-1/2}CM^{-1/2})\\|_F^2$。
        """
        if self.means_ is None:
            raise RuntimeError("MDM 尚未 fit（必须只在训练折上 fit）")
        C = np.asarray(C, dtype=np.float64)
        b, nb, nw = C.shape[0], C.shape[1], C.shape[2]
        out = np.zeros((b, self.classes_.size), dtype=np.float64)
        for ci in range(self.classes_.size):
            W = invsqrtm_spd(self.means_[ci])                 # (Nb,Nw,N,N)
            Wb = W[None, ...]                                  # 广播到 (B,Nb,Nw,N,N)
            L = logm_spd(Wb @ C @ Wb)
            out[:, ci] = np.sum(L * L, axis=(1, 2, 3, 4))
        return out

    def predict(self, C: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmin(self._sq_distances(C), axis=1)]

    def predict_proba(self, C: np.ndarray) -> np.ndarray:
        d = self._sq_distances(C)
        tau = float(np.median(d)) if np.median(d) > 0 else 1.0
        s = -d / tau
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--protocol", default=None,
                        choices=["within_subject_cross_session", "loso"],
                        help="评估协议（覆盖 config.protocol.name）")
    args = parser.parse_args(argv)
    cfg = load_cfg(args)
    if args.protocol:
        cfg.setdefault("protocol", {})["name"] = args.protocol

    tiny = dict(n_subjects=3, n_sessions=2, n_trials_per_class=6, duration=3.0)
    bundle = load_bundle(cfg, args.dry_run, tiny=tiny)
    synthetic = str(bundle.name).startswith("synthetic")
    pre = tag(bundle)

    t0 = time.time()
    prep = preprocess_bundle(bundle, cfg)
    C_raw = trial_covariance(
        prep["Xbm"].astype(np.float64),
        estimator=str(get(cfg, "geometry.estimator", "oas")),
        shrinkage=float(get(cfg, "geometry.shrinkage", 0.0)),
        eps=float(get(cfg, "geometry.eps", 1e-6)))
    y = bundle.y
    n_cls = bundle.n_classes
    nb, nw, n = C_raw.shape[1], C_raw.shape[2], C_raw.shape[3]

    folds = make_folds(cfg, bundle)
    proto = folds[0].protocol
    records: List[Dict[str, Any]] = []
    notes: Dict[str, str] = {}
    ds_name = ("synthetic_" if synthetic else "") + str(get(cfg, "dataset.name", "bci2a"))
    _pd = get(cfg, "baselines.pca_max_dim", 256)
    pca_dim = None if _pd in (None, 0, False) else int(_pd)

    for fold in folds:
        tr, te = fold.train, fold.test
        # ---- 会话重心化（每折重新 fit） ----
        align = RiemannianSessionRecentering(
            level=str(get(cfg, "geometry.align_level", "session")),
            metric=str(get(cfg, "geometry.metric", "riemann")),
            per_band=bool(get(cfg, "geometry.per_band", True)),
            fallback=str(get(cfg, "geometry.align_fallback", "transductive")))
        align.fit(C_raw, bundle.meta, tr)
        C = align.transform(C_raw, bundle.meta)

        # ---- MDM ----
        mdm = MDM(metric=str(get(cfg, "baselines.mdm_metric", "riemann"))).fit(C[tr], y[tr])
        pred = mdm.predict(C[te])
        prob = mdm.predict_proba(C[te])
        mets = compute_metrics(y[te], pred, prob, n_classes=n_cls)
        records += records_to_long(ds_name, proto, "riemann_mdm", mets,
                                   subject=fold.subject, session=fold.session,
                                   fold=fold.fold_id)
        notes["riemann_mdm"] = "自实现乘积流形 MDM（metric=%s）" % get(
            cfg, "baselines.mdm_metric", "riemann")

        # ---- 切空间映射（只 fit 训练折），供后两个基线共用 ----
        mapper = TangentSpaceMapper(metric=str(get(cfg, "geometry.metric", "riemann")),
                                    per_band=bool(get(cfg, "geometry.per_band", True)))
        mapper.fit(C[tr])                      # <<< 只喂训练折
        Tan = mapper.transform(C)

        # ---- Tangent Space + LDA（全局向量化，丢掉节点轴） ----
        V = vectorize_tangent(Tan,
                              use_sqrt2=bool(get(cfg, "baselines.tangent_use_sqrt2", True)))
        clf, _, note = make_classifier("lda", cfg)
        notes["tangent_lda"] = (note + "（全局切空间向量，维度=%d%s）"
                                % (V.shape[1], _pca_note(V.shape[1], pca_dim)))
        pred, prob = _fit_predict(clf, V[tr], y[tr], V[te], pca_dim=pca_dim)
        mets = compute_metrics(y[te], pred, prob, n_classes=n_cls)
        records += records_to_long(ds_name, proto, "tangent_lda", mets,
                                   subject=fold.subject, session=fold.session,
                                   fold=fold.fold_id)

        # ---- 纤维统计 + LDA（保留节点轴的手工读取） ----
        F = build_node_fibers(Tan)                              # (B,N,S,N)
        Sf = fiber_statistics(F, n_bands=nb, n_windows=nw)      # (B,N,D_stat)
        Vf = Sf.reshape((Sf.shape[0], -1)).astype(np.float64)   # (B, N*D_stat)
        assert Sf.shape[2] == fiber_stat_dim(nb, n)
        clf2, _, note2 = make_classifier("lda", cfg)
        notes["fiber_stat_lda"] = (note2 + "（节点纤维手工统计，N*D_stat=%d*%d=%d%s）"
                                   % (n, Sf.shape[2], Vf.shape[1],
                                      _pca_note(Vf.shape[1], pca_dim)))
        pred, prob = _fit_predict(clf2, Vf[tr], y[tr], Vf[te], pca_dim=pca_dim)
        mets = compute_metrics(y[te], pred, prob, n_classes=n_cls)
        records += records_to_long(ds_name, proto, "fiber_stat_lda", mets,
                                   subject=fold.subject, session=fold.session,
                                   fold=fold.fold_id)

        print("%s折 %-14s SPD=(%d,%d,%d,%d) 切空间向量维=%d 纤维统计维=%d"
              % (pre, fold.name, C.shape[0], nb, nw, n, V.shape[1], Vf.shape[1]))

    exp = args.exp_name or ("baseline_riemann_%s_%s" % (ds_name, proto))
    root = str(get(cfg, "paths.outputs", "outputs"))
    path = write_results(exp, records, root=root)
    write_config_snapshot(exp, cfg, root=root)
    write_run_meta(exp, {"synthetic": synthetic, "protocol": proto,
                         "n_folds": len(folds), "notes": notes,
                         "spd_shape": [int(x) for x in C_raw.shape],
                         "pca_max_dim": pca_dim,
                         "align_level": str(get(cfg, "geometry.align_level", "session")),
                         "elapsed_s": round(time.time() - t0, 2),
                         "dry_run": bool(args.dry_run)}, root=root)

    import pandas as pd

    df = pd.DataFrame(records)
    print("%s协议=%s  折数=%d" % (pre, proto, len(folds)))
    for model, g in df[df["metric"] == "accuracy"].groupby("model")["value"]:
        print("%s%-12s accuracy mean=%.4f std=%.4f (n_folds=%d)"
              % (pre, model, g.mean(), g.std(ddof=1) if len(g) > 1 else 0.0, len(g)))
    for k, v in notes.items():
        print("%s  %s: %s" % (pre, k, v))
    print("%s写出: %s" % (pre, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
