#!/usr/bin/env python
"""传统 CSP 系列基线：CSP+LDA、CSP+SVM、FBCSP(+MIBIF)+LDA。

CSP（Common Spatial Patterns，Ramoser et al. 2000）
--------------------------------------------------
对二分类问题，用两类的平均（迹归一化）协方差 $\\bar C_1,\\bar C_2$ 解广义
特征问题

.. math::
   \\bar C_1 w = \\lambda\\,(\\bar C_1+\\bar C_2)\\,w ,

特征值 $\\lambda\\in(0,1)$ 度量该空间滤波器输出方差在两类间的比例。取
$\\lambda$ 最大与最小的各 $m$ 个特征向量组成 $W\\in\\mathbb{R}^{N\\times 2m}$。
特征为对数方差

.. math::
   f_j = \\log\\frac{\\mathrm{var}(w_j^\\top X)}
                    {\\sum_{j'}\\mathrm{var}(w_{j'}^\\top X)} .

**多类**用 one-vs-rest（OVR）：对每个类 $c$ 解 $\\bar C_c$ vs $\\sum_{c'\\ne c}\\bar C_{c'}$，
各取 $m$ 对滤波器，拼接得 $K\\cdot 2m$ 维特征（Naeem et al. 2006 的 OVR-CSP）。

FBCSP（Ang et al. 2008）
------------------------
在 $N_b$ 个子带上各做一次 OVR-CSP，得到 $N_b\\cdot K\\cdot 2m$ 维特征，再用
**MIBIF**（Mutual Information Based Best Individual Feature）选前 $k$ 维：

.. math::
   I(f_j; y) = H(y) - H(y\\mid f_j),

$H$ 用等频直方图（``mibif_bins`` 个分箱）估计的离散熵。
**互信息只在训练折上计算**（分箱边界也只由训练折决定），选出的下标再应用到
测试折 —— 这是 FBCSP 最容易泄漏的一步。

分类器：LDA 用 sklearn ``LinearDiscriminantAnalysis(solver="lsqr",
shrinkage="auto")``；SVM 用 ``SVC``。sklearn 缺失时**自实现 LDA**并跳过 SVM，
并在长表 + run_meta 中明确记录。

用法::

    python scripts/10_run_csp_baselines.py --config configs/bci2a_riemann.yaml \\
        --protocol within_subject_cross_session
    python scripts/10_run_csp_baselines.py --dry-run
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                                # noqa: E402

_v = import_module("00_verify_bci2a")
_s = import_module("02_build_spd_features")
build_parser, load_cfg, load_bundle, tag = (_v.build_parser, _v.load_cfg,
                                           _v.load_bundle, _v.tag)
make_folds = _s.make_folds

from src.evaluation.metrics import compute_metrics                 # noqa: E402
from src.preprocessing.filtering import (DEFAULT_BANDS,            # noqa: E402
                                         bandpass_filter_bank)
from src.utils.config import get                                   # noqa: E402
from src.utils.io import (records_to_long, write_config_snapshot,   # noqa: E402
                          write_results, write_run_meta)

__all__ = ["CSP", "mutual_information_discrete", "mibif_select", "SimpleLDA",
           "make_classifier", "train_only_pca", "main"]

try:                                    # sklearn 是可选依赖
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.svm import SVC
    _HAS_SKLEARN = True
except ImportError:                     # pragma: no cover
    _HAS_SKLEARN = False


# ===================================================================== CSP
class CSP:
    """OVR-CSP 空间滤波器（自实现，不依赖 mne / sklearn）。

    Parameters
    ----------
    n_components : 每个 one-vs-rest 子问题取的滤波器**对**数 $m$
        （即每子问题 $2m$ 个滤波器；二分类时总共 $2m$ 个）。
    reg : 类协方差的对角收缩系数（相对迹尺度），保证广义特征问题可解。
    log : 特征是否取 log（标准 CSP 取 log）。
    """

    def __init__(self, n_components: int = 4, reg: float = 1e-6, log: bool = True):
        self.n_components = int(n_components)
        self.reg = float(reg)
        self.log = bool(log)
        self.filters_: Optional[np.ndarray] = None     # (n_filters, N)
        self.classes_: Optional[np.ndarray] = None

    # -------------------------------------------------------------- 内部
    @staticmethod
    def _class_cov(X: np.ndarray) -> np.ndarray:
        """迹归一化的平均协方差。``X``: ``(B,N,T)``。"""
        Xc = X - X.mean(axis=-1, keepdims=True)
        C = Xc @ np.swapaxes(Xc, -1, -2) / float(max(1, X.shape[-1] - 1))
        tr = np.trace(C, axis1=-2, axis2=-1)
        tr = np.where(tr > 0, tr, 1.0)
        C = C / tr[:, None, None]
        return 0.5 * (C.mean(axis=0) + C.mean(axis=0).T)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CSP":
        """``X``: ``(B,N,T)`` **训练折**信号，``y``: ``(B,)``。"""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 3:
            raise ValueError("CSP.fit 期望 (B,N,T)，收到 %s" % (X.shape,))
        n = X.shape[1]
        self.classes_ = np.unique(y)
        covs = {c: self._class_cov(X[y == c]) for c in self.classes_}
        reg_eye = self.reg * np.eye(n)
        filters: List[np.ndarray] = []
        m = self.n_components
        pairs = ([(self.classes_[0], self.classes_[1])] if self.classes_.size == 2
                 else [(c, None) for c in self.classes_])
        for c, other in pairs:
            Ca = covs[c] + reg_eye
            if other is not None:
                Cb = covs[other] + reg_eye
            else:
                Cb = sum(covs[cc] for cc in self.classes_ if cc != c) \
                    / max(1, self.classes_.size - 1) + reg_eye
            try:
                w, V = scipy.linalg.eigh(Ca, Ca + Cb, check_finite=False)
            except Exception:                        # noqa: BLE001 - 退化到白化
                iC = np.linalg.pinv(scipy.linalg.sqrtm(Ca + Cb).real)
                w, V2 = np.linalg.eigh(iC @ Ca @ iC.T)
                V = iC.T @ V2
            order = np.argsort(w)
            take = min(m, V.shape[1] // 2)
            sel = np.concatenate([order[:take], order[-take:]])
            filters.append(V[:, sel].T)
        self.filters_ = np.concatenate(filters, axis=0)      # (n_filters, N)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """``(B,N,T)`` -> ``(B, n_filters)`` 对数方差特征。"""
        if self.filters_ is None:
            raise RuntimeError("CSP 尚未 fit（必须只在训练折上 fit）")
        X = np.asarray(X, dtype=np.float64)
        Z = np.einsum("fn,bnt->bft", self.filters_, X)
        v = Z.var(axis=-1)
        tot = v.sum(axis=1, keepdims=True)
        v = v / np.where(tot > 0, tot, 1.0)
        return np.log(np.maximum(v, 1e-12)) if self.log else v

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


# ============================================================== MIBIF 选择
def mutual_information_discrete(f: np.ndarray, y: np.ndarray, n_bins: int = 8,
                                edges: Optional[np.ndarray] = None) -> float:
    """$I(f;y)=H(y)-H(y\\mid f)$，特征用等频分箱离散化（nat 为单位）。

    ``edges=None`` 时按 ``f`` 自身的分位数确定分箱边界 —— 因此
    **在训练折上调用**才不泄漏。
    """
    f = np.asarray(f, dtype=np.float64).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if edges is None:
        qs = np.linspace(0, 1, int(n_bins) + 1)[1:-1]
        edges = np.unique(np.quantile(f, qs))
    b = np.digitize(f, edges)
    n = f.size
    _, yc = np.unique(y, return_counts=True)
    py = yc / n
    h_y = float(-np.sum(py * np.log(py)))
    h_y_given_f = 0.0
    for bv in np.unique(b):
        sel = b == bv
        p_b = float(sel.mean())
        _, c = np.unique(y[sel], return_counts=True)
        p = c / c.sum()
        h_y_given_f += p_b * float(-np.sum(p * np.log(p)))
    return max(0.0, h_y - h_y_given_f)


def mibif_select(F_train: np.ndarray, y_train: np.ndarray, k: int,
                 n_bins: int = 8) -> np.ndarray:
    """MIBIF：返回互信息最高的 ``k`` 个特征下标（**只用训练折**）。"""
    F_train = np.asarray(F_train, dtype=np.float64)
    mi = np.array([mutual_information_discrete(F_train[:, j], y_train, n_bins)
                   for j in range(F_train.shape[1])])
    k = int(min(max(1, k), F_train.shape[1]))
    return np.sort(np.argsort(-mi)[:k])


# ================================================================ 分类器
class SimpleLDA:
    """最小实现的收缩 LDA（sklearn 缺失时的回落）。

    共享协方差 $\\Sigma = (1-\\gamma)\\hat\\Sigma + \\gamma\\frac{\\mathrm{tr}
    \\hat\\Sigma}{d}I$，判别函数
    $g_c(x)=x^\\top\\Sigma^{-1}\\mu_c-\\tfrac12\\mu_c^\\top\\Sigma^{-1}\\mu_c+\\log\\pi_c$。
    """

    def __init__(self, shrinkage: float = 0.1):
        self.shrinkage = float(shrinkage)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleLDA":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1)
        self.classes_ = np.unique(y)
        d = X.shape[1]
        mus, priors, Sw = [], [], np.zeros((d, d))
        for c in self.classes_:
            Xc = X[y == c]
            mu = Xc.mean(axis=0)
            mus.append(mu)
            priors.append(len(Xc) / len(X))
            Z = Xc - mu
            Sw += Z.T @ Z
        Sw /= max(1, len(X) - len(self.classes_))
        g = self.shrinkage
        Sw = (1 - g) * Sw + g * (np.trace(Sw) / d) * np.eye(d)
        self.mus_ = np.stack(mus)
        self.log_priors_ = np.log(np.asarray(priors))
        self.prec_ = np.linalg.pinv(Sw)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        M = self.mus_ @ self.prec_
        return X @ M.T - 0.5 * np.sum(M * self.mus_, axis=1)[None, :] + self.log_priors_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.decision_function(X)
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)


def make_classifier(kind: str, cfg: Dict[str, Any]):
    """返回 ``(clf, actual_kind, note)``。sklearn 缺失时自动回落/跳过。"""
    if kind == "lda":
        if _HAS_SKLEARN:
            return (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                    "lda", "sklearn LDA(lsqr, shrinkage=auto)")
        return SimpleLDA(0.1), "lda", "自实现 SimpleLDA（sklearn 缺失）"
    if kind == "svm":
        if not _HAS_SKLEARN:
            return None, "svm", "sklearn 缺失，跳过 SVM"
        return (SVC(C=float(get(cfg, "baselines.svm_C", 1.0)),
                    kernel=str(get(cfg, "baselines.svm_kernel", "rbf")),
                    probability=False),
                "svm", "sklearn SVC")
    raise ValueError("未知分类器 %r" % kind)


def train_only_pca(Ftr: np.ndarray, Fte: np.ndarray, n_comp: int
                   ) -> Tuple[np.ndarray, np.ndarray, int]:
    """训练折 PCA 降维（SVD 实现），返回 ``(Ztr, Zte, 实际维数)``。

    高维线性基线（切空间全局向量、纤维统计展平）的特征维 $D$ 常常远大于训练
    试次数 $n$，此时 LDA 的共享协方差不可辨识、且 $D\\times D$ 矩阵在内存与
    时间上都不可接受（例如 $D=13728$ 需要 ~1.5 GB）。标准处理是先在**训练折
    内**做 PCA 降到 $\\min(D,\\ n-1,\\ \\text{pca\\_max\\_dim})$ 维。

    均值与主成分方向**只用训练折**估计，测试折只做投影 —— 无泄漏。
    """
    mu = Ftr.mean(axis=0, keepdims=True)
    A = Ftr - mu
    k = int(min(n_comp, min(A.shape) - 1))
    k = max(k, 1)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P = Vt[:k].T
    return A @ P, (Fte - mu) @ P, k


def _fit_predict(clf, Ftr, ytr, Fte, pca_dim: Optional[int] = None
                 ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    Ftr = np.asarray(Ftr, dtype=np.float64)
    Fte = np.asarray(Fte, dtype=np.float64)
    if pca_dim is not None and Ftr.shape[1] > int(pca_dim):
        Ftr, Fte, _ = train_only_pca(Ftr, Fte, int(pca_dim))
    # 特征标准化：均值/方差**只用训练折**估计
    mu, sd = Ftr.mean(axis=0), Ftr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Ztr, Zte = (Ftr - mu) / sd, (Fte - mu) / sd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(Ztr, ytr)
        pred = np.asarray(clf.predict(Zte)).reshape(-1)
        prob = None
        if hasattr(clf, "predict_proba"):
            try:
                prob = np.asarray(clf.predict_proba(Zte), dtype=float)
            except Exception:                        # noqa: BLE001
                prob = None
    return pred, prob


# ==================================================================== main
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
    sfreq = float(bundle.sfreq)
    bands = [tuple(map(float, b)) for b in get(cfg, "preprocess.bands", DEFAULT_BANDS)]
    wide = (min(b[0] for b in bands), max(b[1] for b in bands))
    X_wide = bandpass_filter_bank(bundle.X, sfreq, bands=[wide],
                                  order=int(get(cfg, "preprocess.filter_order", 4)))[:, 0]
    Xb = bandpass_filter_bank(bundle.X, sfreq, bands=bands,
                              order=int(get(cfg, "preprocess.filter_order", 4)))
    y = bundle.y
    n_cls = bundle.n_classes
    m = int(get(cfg, "baselines.csp_components", 4))
    k_sel = int(get(cfg, "baselines.fbcsp_select_k", 8))
    n_bins = int(get(cfg, "baselines.mibif_bins", 8))

    folds = make_folds(cfg, bundle)
    proto = folds[0].protocol
    records: List[Dict[str, Any]] = []
    notes: Dict[str, str] = {}
    ds_name = ("synthetic_" if synthetic else "") + str(get(cfg, "dataset.name", "bci2a"))

    for fold in folds:
        tr, te = fold.train, fold.test
        # ---- CSP（宽带） ----
        csp = CSP(n_components=m).fit(X_wide[tr], y[tr])
        Ftr, Fte = csp.transform(X_wide[tr]), csp.transform(X_wide[te])
        for kind in ("lda", "svm"):
            clf, actual, note = make_classifier(kind, cfg)
            notes["csp_" + kind] = note
            if clf is None:
                continue
            pred, prob = _fit_predict(clf, Ftr, y[tr], Fte)
            mets = compute_metrics(y[te], pred, prob, n_classes=n_cls)
            records += records_to_long(ds_name, proto, "csp_" + kind, mets,
                                       subject=fold.subject, session=fold.session,
                                       fold=fold.fold_id)
        # ---- FBCSP（多频带 + MIBIF） ----
        fb_tr, fb_te = [], []
        for jb in range(Xb.shape[1]):
            c = CSP(n_components=m).fit(Xb[tr, jb], y[tr])
            fb_tr.append(c.transform(Xb[tr, jb]))
            fb_te.append(c.transform(Xb[te, jb]))
        Gtr, Gte = np.concatenate(fb_tr, axis=1), np.concatenate(fb_te, axis=1)
        sel = mibif_select(Gtr, y[tr], k_sel, n_bins=n_bins)   # 只用训练折
        clf, actual, note = make_classifier("lda", cfg)
        notes["fbcsp"] = note + " + MIBIF(train-only, k=%d/%d)" % (sel.size, Gtr.shape[1])
        pred, prob = _fit_predict(clf, Gtr[:, sel], y[tr], Gte[:, sel])
        mets = compute_metrics(y[te], pred, prob, n_classes=n_cls)
        records += records_to_long(ds_name, proto, "fbcsp", mets,
                                   subject=fold.subject, session=fold.session,
                                   fold=fold.fold_id)
        print("%s折 %-14s CSP维=%d FBCSP维=%d->%d"
              % (pre, fold.name, Ftr.shape[1], Gtr.shape[1], sel.size))

    exp = args.exp_name or ("baseline_csp_%s_%s" % (ds_name, proto))
    root = str(get(cfg, "paths.outputs", "outputs"))
    path = write_results(exp, records, root=root)
    write_config_snapshot(exp, cfg, root=root)
    write_run_meta(exp, {"synthetic": synthetic, "protocol": proto,
                         "n_folds": len(folds), "sklearn": _HAS_SKLEARN,
                         "classifier_notes": notes,
                         "wide_band": list(wide), "bands": [list(b) for b in bands],
                         "elapsed_s": round(time.time() - t0, 2),
                         "dry_run": bool(args.dry_run)}, root=root)

    import pandas as pd

    df = pd.DataFrame(records)
    summary = df[df["metric"] == "accuracy"].groupby("model")["value"]
    print("%s协议=%s  折数=%d  sklearn=%s" % (pre, proto, len(folds), _HAS_SKLEARN))
    for model, g in summary:
        print("%s%-10s accuracy mean=%.4f std=%.4f (n_folds=%d)"
              % (pre, model, g.mean(), g.std(ddof=1) if len(g) > 1 else 0.0, len(g)))
    for k, v in notes.items():
        print("%s  %s: %s" % (pre, k, v))
    print("%s写出: %s" % (pre, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
