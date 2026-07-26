"""DARP-Fusion model components.

Submodules
----------
encoders
    Dilated causal residual TCN (EEG) and BiGRU (fNIRS).
daa
    Delay-aware alignment and its three alignment controls.
lsrpf
    Per-timestep low-rank sparse residual polynomial fusion.
darp
    The assembled model and its ablation variants.
baselines
    Competitor models behind one ``fit`` / ``predict`` interface.
"""

from src.darp.models.baselines import (
    BASELINE_REGISTRY,
    BaselineModel,
    SklearnBaseline,
    TorchBaseline,
    build_baseline,
)
from src.darp.models.daa import DAA_MODES, DelayAwareAlignment, NoAlignment, extract_candidate
from src.darp.models.darp import (
    DARPConfig,
    DARPFusion,
    build_variant,
    count_parameters,
    module_parameter_report,
)
from src.darp.models.encoders import BiGRUEncoder, TCNEncoder, receptive_field
from src.darp.models.lsrpf import (
    LSRPF,
    LinearConcatFusion,
    PoolFirstLSRPF,
    expected_l0,
    hard_concrete_gate,
    plain_sigmoid_gate,
)

__all__ = [
    "BASELINE_REGISTRY",
    "BaselineModel",
    "BiGRUEncoder",
    "DAA_MODES",
    "DARPConfig",
    "DARPFusion",
    "DelayAwareAlignment",
    "LSRPF",
    "LinearConcatFusion",
    "NoAlignment",
    "PoolFirstLSRPF",
    "SklearnBaseline",
    "TCNEncoder",
    "TorchBaseline",
    "build_baseline",
    "build_variant",
    "count_parameters",
    "expected_l0",
    "extract_candidate",
    "hard_concrete_gate",
    "module_parameter_report",
    "plain_sigmoid_gate",
    "receptive_field",
]
