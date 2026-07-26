"""Verified constants for the Shin 2018 n-back dataset and the DARP-Fusion model.

Every dataset value here was checked against Shin et al., Sci. Data 5:180003
(2018) during the 13-referee review. The original manuscript had several of them
wrong. Do not change any value in this file without a citation to the source.

See ../../SPEC.md for the full contract and the reasoning behind each choice.
"""

from __future__ import annotations

# --- Dataset: Shin 2018 n-back ------------------------------------------------
# NOT Shin 2017 (29 subjects, motor imagery / mental arithmetic, 12.5 Hz fNIRS).
DATASET_URL = "https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/"

N_SUBJECTS = 26
N_SESSIONS = 3            # all recorded within ONE ~3.5 h visit, not across days
BLOCKS_PER_COND_PER_SESSION = 3
BLOCKS_PER_COND = N_SESSIONS * BLOCKS_PER_COND_PER_SESSION  # 9

CUE_S = 2.0
TASK_S = 40.0
REST_S = 20.0
N_TRIALS_PER_BLOCK = 20
SOA_S = 2.0               # single digit 0.5 s on, then 1.5 s fixation

# EEG: 30 electrodes on the international 10-5 system; TP9 = reference,
# TP10 = ground, so only 28 carry signal. The manuscript originally said 30,
# which made its feature tensor wrong by 8 dimensions.
EEG_SFREQ_RAW = 1000.0
EEG_N_ELECTRODES_TOTAL = 30
EEG_REFERENCE = "TP9"
EEG_GROUND = "TP10"
EEG_N_CHANNELS = 28

# Verified verbatim against the open-access text (PMC5810421): "Thirty EEG
# active electrodes were placed on a stretchy fabric cap (EASYCAP) according to
# the international 10-5 system (Fp1, Fp2, AFF5h, ... TP9 (reference) and TP10
# (ground))". AFF5h and AFF6h are 10-5 labels with no 10-20 equivalent, so a
# lookup keyed on 10-20 names would silently drop the two frontal electrodes
# closest to the midline theta the paper's argument rests on.
EEG_MONTAGE_10_5 = (
    "Fp1", "Fp2", "AFF5h", "AFF6h", "AFz", "F1", "F2", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6", "Pz",
    "P3", "P4", "P7", "P8", "POz", "O1", "O2", EEG_REFERENCE, EEG_GROUND,
)
EEG_SIGNAL_CHANNELS = tuple(
    ch for ch in EEG_MONTAGE_10_5 if ch not in (EEG_REFERENCE, EEG_GROUND)
)
assert len(EEG_MONTAGE_10_5) == EEG_N_ELECTRODES_TOTAL
assert len(EEG_SIGNAL_CHANNELS) == EEG_N_CHANNELS

# fNIRS: 16 sources + 16 detectors -> 36 channels at 10.4 Hz, 30 mm separation.
# 10.4 Hz is correct; 12.5 Hz belongs to the different Shin 2017 dataset.
FNIRS_SFREQ_RAW = 10.4
FNIRS_N_CHANNELS = 36
FNIRS_SD_SEPARATION_MM = 30.0
FNIRS_COVERAGE = {"frontal": 16, "motor": 8, "parietal": 8, "occipital": 4}
FNIRS_HAS_SHORT_CHANNELS = False   # uniform 30 mm -> no short-separation regression

# Behavioural performance reported by Shin et al. The manuscript originally
# quoted 95.2/91.8/88.4, which appears nowhere in that paper.
BEHAVIOUR_ACC = {"0-back": (99.0, 1.8), "2-back": (88.1, 11.1), "3-back": (73.5, 14.5)}
BEHAVIOUR_RT_MS = {"0-back": (359, 114), "2-back": (761, 201), "3-back": (833, 195)}

CONDITIONS = ("0-back", "2-back", "3-back")
PRIMARY_TASK = ("0-back", "2-back")

# --- Preprocessing ------------------------------------------------------------
WINDOW_S = 2.0            # matches the 2 s stimulus-onset asynchrony
EEG_SFREQ = 250.0         # after anti-aliased decimation
FNIRS_SFREQ = 10.0        # 10.4 x 2 s = 20.8 samples is non-integer; resample first

T_E = int(TASK_S / WINDOW_S)                       # 20 task windows
N_REST_WINDOWS = 5                                 # first 10 s of the rest period
T_F = T_E + N_REST_WINDOWS                         # 25 -- the shift must reach forward

EEG_BANDPASS_HZ = (0.5, 70.0)   # upper edge 25 Hz above the highest analysis band
EEG_NOTCH_HZ = (50.0, 100.0)    # European mains and second harmonic
EEG_DECIM_ANTIALIAS_HZ = 100.0
EEG_BANDS = {                    # half-open, so no FFT bin lands in two bands
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
}
MULTITAPER_ANALYSIS_S = 4.0
MULTITAPER_NW = 3.0
MULTITAPER_N_TAPERS = 5

EEG_PTP_REJECT_UV = 150.0
EEG_MIN_VALID_WINDOWS = 16
ICLABEL_ARTIFACT_P = 0.8
ICLABEL_BRAIN_P = 0.2

FNIRS_BANDPASS_HZ = (0.01, 0.09)
FNIRS_MAYER_BAND_HZ = (0.08, 0.12)   # for the Mayer-band control only
FNIRS_SCI_THRESHOLD = 0.75
FNIRS_BASELINE_S = 5.0               # final 5 s of the preceding rest period
CHROMOPHORES = ("HbO", "HbR")        # HbT excluded: exact linear combination
FNIRS_WINDOW_FEATURES = ("mean", "slope")

# --- Feature tensor shapes ----------------------------------------------------
N_EEG_FEATURES = EEG_N_CHANNELS * len(EEG_BANDS)                       # 112
N_FNIRS_FEATURES = (
    FNIRS_N_CHANNELS * len(CHROMOPHORES) * len(FNIRS_WINDOW_FEATURES)  # 144
)
SHAPE_X_E = (T_E, N_EEG_FEATURES)      # (20, 112)
SHAPE_X_F = (T_F, N_FNIRS_FEATURES)    # (25, 144)

# --- Model --------------------------------------------------------------------
D_MODEL = 64
TCN_DILATIONS = (1, 1, 2)   # receptive field 9 windows = 18 s.
                            # [1,2,4] would give 30 s, so E[t] and E[t+4] would
                            # share >70% of their support and the delay
                            # candidates would be near-identical by construction.
TCN_KERNEL = 3
GRU_HIDDEN = 32             # bidirectional -> 2 x 32 = 64, matches D_MODEL
DROPOUT = 0.2

DELAY_SHIFTS = (0, 1, 2, 3, 4)                    # window indices
DELAY_SECONDS = tuple(k * WINDOW_S for k in DELAY_SHIFTS)   # (0, 2, 4, 6, 8)
K_MAX = max(DELAY_SHIFTS)

HARD_CONCRETE_GAMMA = -0.1
HARD_CONCRETE_ZETA = 1.1
TAU_START, TAU_END, TAU_ANNEAL_EPOCHS = 1.0, 0.1, 100

# --- Evaluation ---------------------------------------------------------------
N_OUTER_FOLDS = N_SUBJECTS          # 26
N_INNER_FOLDS = 5                   # subject-grouped, not inner LOSO
GRID_R = (8, 16, 32)
GRID_LAMBDA = (1e-4, 1e-3, 1e-2)
SEEDS = (0, 1, 2)

MAX_EPOCHS = 200
PATIENCE = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4

BLOCKS_PER_SUBJECT_BINARY = 2 * BLOCKS_PER_COND      # 18
N_BLOCKS_BINARY = N_SUBJECTS * BLOCKS_PER_SUBJECT_BINARY  # 468
CHANCE_LEVEL = 50.0
BA_QUANTUM_PP = 100.0 / BLOCKS_PER_SUBJECT_BINARY    # 5.56 pp per fold
SESOI_PP = 3.0                                       # smallest effect of interest
N_PERMUTATIONS = 10_000

ROI_VOCABULARY = ("prefrontal", "central_motor", "parietal", "occipital")
