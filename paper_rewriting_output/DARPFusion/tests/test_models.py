"""Tests for the DARP-Fusion model components.

The centrepiece is :func:`test_alignment_cancels_under_pool_first_but_not_per_timestep`,
which encodes the defect three referees derived independently: because mean
pooling is linear and the delay-attention weights are time-invariant,
``MeanPool(sum_k a_k F^(k)) == sum_k a_k MeanPool(F^(k))``, so a fusion layer
that pools before forming the cross-modal product cannot see the alignment at
all. That test fails if anyone ever moves the pooling back in front of the
product.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.darp.constants import (
    D_MODEL,
    DELAY_SHIFTS,
    GRU_HIDDEN,
    HARD_CONCRETE_GAMMA,
    HARD_CONCRETE_ZETA,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    T_E,
    T_F,
    TCN_DILATIONS,
    TCN_KERNEL,
)
from src.darp.models.baselines import (
    BASELINE_REGISTRY,
    ConcatMLP,
    build_baseline,
    solve_hidden_width,
)
from src.darp.models.daa import DelayAwareAlignment, NoAlignment, extract_candidate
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
    PoolFirstLSRPF,
    expected_l0,
    hard_concrete_gate,
    plain_sigmoid_gate,
)

BATCH = 6


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)
    np.random.seed(0)


def _inputs(batch: int = BATCH):
    return (
        torch.randn(batch, T_E, N_EEG_FEATURES),
        torch.randn(batch, T_F, N_FNIRS_FEATURES),
    )


def _hidden(batch: int = BATCH):
    return torch.randn(batch, T_E, D_MODEL), torch.randn(batch, T_F, D_MODEL)


# --- the regression test for the design flaw ---------------------------------


def test_alignment_cancels_under_pool_first_but_not_per_timestep() -> None:
    """Per-timestep fusion sees a temporal re-pairing; pool-first fusion cannot.

    Part (a) is the end-to-end statement: two fNIRS inputs differing only by a
    temporal shift must give different logits. Part (b) is the exact algebraic
    demonstration on the fusion layer: rolling the aligned fNIRS sequence
    circularly leaves its temporal mean bit-for-bit unchanged, so the defective
    pool-first ordering returns an identical embedding, while the per-timestep
    ordering does not. Part (c) states the referees' identity directly.
    """
    torch.manual_seed(0)

    # (a) end to end: a temporal shift of the fNIRS input changes the output.
    model = DARPFusion(DARPConfig(rank=8)).eval()
    x_e, x_f = _inputs()
    x_f_shifted = torch.roll(x_f, shifts=1, dims=1)
    with torch.no_grad():
        logits_a, _ = model(x_e, x_f)
        logits_b, _ = model(x_e, x_f_shifted)
    assert not torch.allclose(logits_a, logits_b, atol=1e-6), (
        "the full model is blind to a temporal shift of fNIRS"
    )

    # (b) the exact cancellation, at model level, on hidden sequences we control
    #     completely. A circular roll leaves the temporal mean bit-for-bit equal
    #     and changes only which e_t each f_t is paired with.
    step_model = DARPFusion(DARPConfig(rank=8, use_daa=False)).eval()
    pool_model = DARPFusion(DARPConfig(rank=8, use_daa=False, pool_first=True)).eval()
    pool_model.load_state_dict(step_model.state_dict())

    e_h, f_h = _hidden()
    f_rolled = f_h.clone()
    f_rolled[:, :T_E] = torch.roll(f_h[:, :T_E], shifts=3, dims=1)
    assert torch.allclose(f_h[:, :T_E].mean(dim=1), f_rolled[:, :T_E].mean(dim=1), atol=1e-6), (
        "the construction is only meaningful if the two inputs share a temporal mean"
    )

    with torch.no_grad():
        step_a, _ = step_model.forward_from_hidden(e_h, f_h, tau=0.1)
        step_b, _ = step_model.forward_from_hidden(e_h, f_rolled, tau=0.1)
        pool_a, _ = pool_model.forward_from_hidden(e_h, f_h, tau=0.1)
        pool_b, _ = pool_model.forward_from_hidden(e_h, f_rolled, tau=0.1)

    assert torch.allclose(pool_a, pool_b, atol=1e-6), (
        "pool-first fusion should be exactly blind to the re-pairing; if this "
        "fails the demonstration itself is broken"
    )
    assert not torch.allclose(step_a, step_b, atol=1e-4), (
        "the assembled model has become insensitive to temporal alignment -- "
        "the pooling has been moved back in front of the cross-modal product"
    )

    # The same statement on the fusion layer alone, so a regression is localised.
    e_t = torch.randn(BATCH, T_E, D_MODEL)
    f_t = torch.randn(BATCH, T_E, D_MODEL)
    f_t_rolled = torch.roll(f_t, shifts=3, dims=1)
    per_step = LSRPF(D_MODEL, rank=8).eval()
    pool_first = PoolFirstLSRPF(D_MODEL, rank=8).eval()
    pool_first.load_state_dict(per_step.state_dict())
    with torch.no_grad():
        assert not torch.allclose(
            per_step(e_t, f_t, 0.1)[0], per_step(e_t, f_t_rolled, 0.1)[0], atol=1e-4
        )
        assert torch.allclose(
            pool_first(e_t, f_t, 0.1)[0], pool_first(e_t, f_t_rolled, 0.1)[0], atol=1e-6
        )

    # (c) the identity the referees derived, stated on the DAA output itself.
    daa = DelayAwareAlignment(D_MODEL, DELAY_SHIFTS, T_E).eval()
    e_h, f_h = _hidden()
    with torch.no_grad():
        f_tilde, alpha = daa(e_h, f_h)
        pooled_after = f_tilde.mean(dim=1)
        pooled_before = (alpha[:, :, None] * daa.pooled_candidate_means(f_h)).sum(dim=1)
    assert torch.allclose(pooled_after, pooled_before, atol=1e-5), (
        "MeanPool is linear and alpha is time-invariant, so these must be equal"
    )


def test_pool_first_variant_of_full_model_is_reachable_but_flagged() -> None:
    """The defective ordering is reachable only through an explicit flag."""
    flawed = build_variant("pool_first")
    assert isinstance(flawed.fusion, PoolFirstLSRPF)
    assert not isinstance(DARPFusion().fusion, PoolFirstLSRPF)


# --- shapes ------------------------------------------------------------------


def test_encoder_output_shapes() -> None:
    """Both encoders emit ``(B, T, 64)`` at the contracted lengths."""
    x_e, x_f = _inputs()
    assert TCNEncoder()(x_e).shape == (BATCH, T_E, D_MODEL)
    assert BiGRUEncoder()(x_f).shape == (BATCH, T_F, D_MODEL)
    assert 2 * GRU_HIDDEN == D_MODEL


def test_module_output_shapes_match_spec() -> None:
    """DAA, LSRPF and the classifier match the SPEC Sec. 1 shape contract."""
    e, f = _hidden()
    daa = DelayAwareAlignment().eval()
    f_tilde, alpha = daa(e, f)
    assert f_tilde.shape == (BATCH, T_E, D_MODEL)
    assert alpha.shape == (BATCH, len(DELAY_SHIFTS))

    h, aux = LSRPF().eval()(e, f_tilde)
    assert h.shape == (BATCH, D_MODEL)
    assert aux["lin"].shape == aux["poly"].shape == aux["res"].shape == (BATCH, D_MODEL)

    x_e, x_f = _inputs()
    logits, aux = DARPFusion().eval()(x_e, x_f)
    assert logits.shape == (BATCH, 2)
    assert aux["alpha"].shape == (BATCH, len(DELAY_SHIFTS))


def test_tcn_receptive_field_is_18_seconds() -> None:
    """Dilations (1, 1, 2) give 9 windows = 18 s, not the 30 s of (1, 2, 4)."""
    assert receptive_field(TCN_DILATIONS, TCN_KERNEL) == 9
    assert receptive_field((1, 2, 4), TCN_KERNEL) == 15


def test_tcn_is_causal() -> None:
    """Output step t must not depend on any input step after t."""
    enc = TCNEncoder().eval()
    x = torch.randn(1, T_E, N_EEG_FEATURES)
    x_perturbed = x.clone()
    x_perturbed[0, -1] += 10.0
    with torch.no_grad():
        a, b = enc(x), enc(x_perturbed)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


# --- parameter budget --------------------------------------------------------


@pytest.mark.parametrize(
    "rank,expected_fusion,expected_total",
    [(8, 22_282, 109_451), (32, 26_914, 114_083)],
)
def test_parameter_counts_match_spec_table(
    rank: int, expected_fusion: int, expected_total: int
) -> None:
    """Per-module counts equal the SPEC Sec. 1 budget exactly."""
    report = module_parameter_report(DARPFusion(DARPConfig(rank=rank)))
    assert report["eeg_branch"] == 44_672
    assert report["fnirs_branch"] == 34_176
    assert report["daa_scorer"] == 8_321
    assert report["lsrpf_and_classifier"] == expected_fusion
    assert report["total"] == expected_total


def test_parameter_count_arithmetic_is_explainable() -> None:
    """Each budget line is reproduced from first principles, not just measured."""
    d = D_MODEL
    eeg = (N_EEG_FEATURES * d + d) + len(TCN_DILATIONS) * (d * d * TCN_KERNEL + d + 2 * d)
    gru = 2 * (3 * GRU_HIDDEN * N_FNIRS_FEATURES + 3 * GRU_HIDDEN**2 + 2 * 3 * GRU_HIDDEN)
    scorer = (2 * d * d + d) + (d + 1)
    fusion_r8 = 2 * d * d + (3 * 8 * d + 8) + (2 * d * d + d) + (d * d + d) + (d * 2 + 2)
    assert (eeg, gru, scorer, fusion_r8) == (44_672, 34_176, 8_321, 22_282)


# --- W_1 orientation ---------------------------------------------------------


def test_residual_branch_w1_is_d_by_2d() -> None:
    """``W_1`` consumes ``[e_t ; f_t]``; the original ``(2d, d)`` was non-conformable."""
    fusion = LSRPF(D_MODEL, rank=8)
    assert tuple(fusion.w1.weight.shape) == (D_MODEL, 2 * D_MODEL)
    z = torch.randn(BATCH, T_E, 2 * D_MODEL)
    assert fusion.w1(z).shape == (BATCH, T_E, D_MODEL)
    with pytest.raises(RuntimeError):
        fusion.w1(torch.randn(BATCH, T_E, D_MODEL))


# --- gate --------------------------------------------------------------------


def test_hard_concrete_reaches_exact_zero_and_one_but_sigmoid_cannot() -> None:
    """Stretch-and-clip is what makes the retained-component analysis non-vacuous."""
    logits = torch.zeros(4096)
    hard = hard_concrete_gate(logits, tau=0.5, stochastic=True)
    assert (hard == 0.0).any(), "no gate reached exactly zero"
    assert (hard == 1.0).any(), "no gate reached exactly one"
    assert hard.min() >= 0.0 and hard.max() <= 1.0

    soft = plain_sigmoid_gate(logits, tau=0.5, stochastic=True)
    assert (soft > 0.0).all() and (soft < 1.0).all(), (
        "a plain sigmoid gate is strictly interior, so an L1 penalty can never prune"
    )

    # Deterministic inference gate: a very negative logit prunes exactly.
    off = hard_concrete_gate(torch.tensor([-50.0]), tau=0.1, stochastic=False)
    assert float(off[0]) == 0.0


def test_expected_l0_is_differentiable_and_decreases_with_negative_logits() -> None:
    """The closed-form penalty must have a usable gradient everywhere."""
    logits = torch.tensor([2.0, 0.0, -2.0], requires_grad=True)
    penalty = expected_l0(logits, tau=0.5)
    penalty.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad > 0), "penalty must increase with the logit"

    tau = 0.5
    values = [
        float(expected_l0(torch.full((8,), v), tau)) for v in (4.0, 1.0, 0.0, -1.0, -4.0)
    ]
    assert all(a > b for a, b in zip(values, values[1:])), values
    shift = tau * math.log(-HARD_CONCRETE_GAMMA / HARD_CONCRETE_ZETA)
    assert math.isclose(
        float(expected_l0(torch.zeros(1), tau)), float(torch.sigmoid(torch.tensor(-shift)))
    )


def test_sparsity_can_actually_prune_components() -> None:
    """A trained-down gate logit yields a genuinely retained subset."""
    fusion = LSRPF(D_MODEL, rank=8).eval()
    with torch.no_grad():
        fusion.gate_logits.copy_(torch.tensor([5.0, 5.0, -50.0, -50.0, -50.0, 5.0, -50.0, 5.0]))
    assert fusion.n_retained(tau=0.1) == 4


# --- unit-sphere constraint --------------------------------------------------


def test_factors_are_unit_norm_after_renormalisation() -> None:
    """Without this the gate scale is unidentifiable and 'retained' is arbitrary."""
    fusion = LSRPF(D_MODEL, rank=16)
    with torch.no_grad():
        fusion.u.mul_(7.3)
        fusion.v.mul_(0.02)
        fusion.w.mul_(-4.0)
    fusion.renormalize_factors()
    for p in (fusion.u, fusion.v, fusion.w):
        assert torch.allclose(p.norm(dim=1), torch.ones(16), atol=1e-5)


def test_renormalisation_runs_after_every_optimizer_step() -> None:
    """The trainer restores the constraint the optimizer breaks."""
    from src.darp.eval.trainer import TrainConfig, fit_torch_model

    model = DARPFusion(DARPConfig(rank=4))
    data = (
        np.random.randn(16, T_E, N_EEG_FEATURES).astype("float32"),
        np.random.randn(16, T_F, N_FNIRS_FEATURES).astype("float32"),
        np.array([0, 1] * 8),
    )
    fit_torch_model(model, data, config=TrainConfig(max_epochs=2, batch_size=8), fixed_epochs=2)
    for p in (model.fusion.u, model.fusion.v, model.fusion.w):
        assert torch.allclose(p.norm(dim=1), torch.ones(4), atol=1e-5)


# --- DAA semantics -----------------------------------------------------------


def test_daa_softmax_sums_to_one_over_five_candidates() -> None:
    """Alpha is a convex mixture over exactly the five candidate delays."""
    daa = DelayAwareAlignment().eval()
    e, f = _hidden()
    _, alpha = daa(e, f)
    assert alpha.shape[1] == len(DELAY_SHIFTS) == 5
    assert torch.allclose(alpha.sum(dim=1), torch.ones(BATCH), atol=1e-6)
    assert (alpha >= 0).all()


def test_daa_scorer_is_shared_across_candidates() -> None:
    """One ``g_theta`` scores all five candidates, so the scores are commensurable."""
    daa = DelayAwareAlignment().eval()
    assert count_parameters(daa) == count_parameters(daa.scorer) == 8_321

    e = torch.randn(BATCH, T_E, D_MODEL)
    f_constant = torch.randn(BATCH, 1, D_MODEL).expand(-1, T_F, -1).contiguous()
    with torch.no_grad():
        _, alpha = daa(e, f_constant)
    assert torch.allclose(alpha, torch.full_like(alpha, 1.0 / 5), atol=1e-6), (
        "identical candidates must receive identical scores under a shared scorer"
    )


def test_shift_direction_pairs_eeg_with_later_fnirs() -> None:
    """Row t of candidate k is the fNIRS window observed 2k seconds LATER."""
    f = torch.arange(T_F, dtype=torch.float32).reshape(1, T_F, 1).expand(1, T_F, D_MODEL)
    for k in DELAY_SHIFTS:
        cand = extract_candidate(f, k, T_E)
        assert cand.shape == (1, T_E, D_MODEL)
        for t in (0, 5, T_E - 1):
            assert float(cand[0, t, 0]) == float(t + k), (
                f"candidate {k} row {t} must come from fNIRS window {t + k}"
            )


def test_shift_never_truncates_eeg() -> None:
    """T_F = 25 > T_E = 20 is load-bearing: every candidate has full EEG length."""
    assert T_F >= T_E + max(DELAY_SHIFTS)
    f = torch.randn(1, T_F, D_MODEL)
    assert all(extract_candidate(f, k, T_E).shape[1] == T_E for k in DELAY_SHIFTS)
    with pytest.raises(ValueError):
        extract_candidate(torch.randn(1, T_E, D_MODEL), 4, T_E)
    with pytest.raises(ValueError):
        DARPConfig(t_f=T_E)


def test_alignment_controls_behave_as_specified() -> None:
    """The three alignment controls each remove exactly what they claim to."""
    e, f = _hidden()

    matched = DelayAwareAlignment(mode="parameter_matched").eval()
    with torch.no_grad():
        out, alpha = matched(e, f)
    assert torch.allclose(alpha, torch.full_like(alpha, 0.2), atol=1e-6)
    assert torch.allclose(out, f[:, :T_E], atol=1e-5)
    assert count_parameters(matched) == 8_321

    reverse = DelayAwareAlignment(mode="reverse_delay").eval()
    assert reverse.shifts == (0, -1, -2, -3, -4)
    assert reverse.candidates(f)[1].shape == (BATCH, T_E, D_MODEL)
    assert torch.allclose(reverse.candidates(f)[1][:, 0], torch.zeros(BATCH, D_MODEL))
    assert torch.allclose(reverse.candidates(f)[1][:, 1:], f[:, : T_E - 1])

    torch.manual_seed(1)
    permuted = DelayAwareAlignment(mode="shift_permutation").eval()
    outs = {tuple(permuted(e, f)[0].flatten()[:4].tolist()) for _ in range(20)}
    assert len(outs) > 1, "shift permutation must actually randomise the assignment"


def test_no_alignment_ablation_takes_the_unshifted_prefix() -> None:
    """``w/o DAA`` uses F[:, :T_E] and contributes no scorer parameters."""
    e, f = _hidden()
    out, alpha = NoAlignment()(e, f)
    assert torch.allclose(out, f[:, :T_E])
    assert alpha.shape == (BATCH, 1)
    assert count_parameters(build_variant("wo_daa").align) == 0


# --- ablations ---------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "full",
        "wo_daa",
        "wo_lsrpf",
        "wo_residual",
        "wo_sparsity",
        "parameter_matched",
        "reverse_delay",
        "shift_permutation",
        "pool_first",
    ],
)
def test_every_variant_runs_and_emits_logits(name: str) -> None:
    """Every ablation and control is instantiable and produces ``(B, C)`` logits."""
    model = build_variant(name).eval()
    x_e, x_f = _inputs()
    with torch.no_grad():
        logits, aux = model(x_e, x_f, tau=0.5)
    assert logits.shape == (BATCH, 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(model.sparsity_penalty(0.5))


def test_ablations_remove_the_parameters_they_claim_to() -> None:
    """Ablation parameter counts move in the expected direction."""
    full = count_parameters(build_variant("full"))
    assert count_parameters(build_variant("wo_daa")) == full - 8_321
    assert count_parameters(build_variant("wo_residual")) == full - (
        2 * D_MODEL * D_MODEL + D_MODEL + D_MODEL * D_MODEL + D_MODEL
    )
    assert count_parameters(build_variant("wo_sparsity")) == full - 8
    assert count_parameters(build_variant("parameter_matched")) == full


def test_gradients_flow_through_every_branch() -> None:
    """Loss gradients reach the encoders, the scorer and all three fusion branches."""
    model = DARPFusion(DARPConfig(rank=8))
    x_e, x_f = _inputs()
    logits, _ = model(x_e, x_f, tau=0.5)
    (logits.sum() + model.sparsity_penalty(0.5)).backward()
    for name in (
        "eeg_encoder.proj.weight",
        "fnirs_encoder.gru.weight_ih_l0",
        "align.scorer.0.weight",
        "fusion.w_e.weight",
        "fusion.u",
        "fusion.gate_logits",
        "fusion.w1.weight",
        "classifier.weight",
    ):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all(), name


# --- baselines ---------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(BASELINE_REGISTRY))
def test_baselines_share_one_fit_predict_interface(name: str) -> None:
    """Shallow and deep baselines are interchangeable from the evaluation loop."""
    rng = np.random.default_rng(0)
    n = 24
    y = np.array([0, 1] * (n // 2))
    x_e = rng.normal(size=(n, T_E, N_EEG_FEATURES)) + y[:, None, None]
    x_f = rng.normal(size=(n, T_F, N_FNIRS_FEATURES)) + y[:, None, None]

    model = build_baseline(name)
    if BASELINE_REGISTRY[name] == "deep":
        model.train_kwargs = {"max_epochs": 2, "batch_size": 8}
    model.fit(x_e, x_f, y, val=(x_e, x_f, y), seed=0, n_epochs=2)
    proba = model.predict_proba(x_e, x_f)
    assert proba.shape == (n, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert model.predict(x_e, x_f).shape == (n,)


def test_concat_mlp_is_parameter_matched() -> None:
    """The capacity control really matches DARP-Fusion's parameter count."""
    target = count_parameters(DARPFusion(DARPConfig(rank=8)))
    assert target == 109_451
    mlp = ConcatMLP(target_params=target)
    n = sum(p.numel() for p in mlp.parameters())
    assert abs(n - target) / target < 0.01, (n, target)
    assert solve_hidden_width(256, 2, 10_000) > 0
