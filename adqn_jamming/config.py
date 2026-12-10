"""Shared settings - matched to the ISRJ HDF5 file inspected on 2026-12-09.

File summary (from 01_inspect_h5.py):
  105,000 observations = 5,000 base conditions x 21 SNR levels (-20..+20 dB, 2 dB)
  6 groups, ~833-834 base conditions each, complex64 IQ, gzip, 1 row per chunk
  fs = 10 MHz, target delay = 500 samples, strategies = ISDRJ, ISPRJ, ISCRJ
  SNR reference = signal power over active target-echo samples
"""

# ---- path to your dataset (or pass it on the command line) ----
H5_PATH = r"ISRJ_dataset.h5"          # <-- change to your file's path
SUBSET_PATH = "subset.npz"
RUN_DIR = "runs/adqn_subset"

# ---- dataset layout (names exactly as in the file) ----
GROUPS = ["LFM", "BARKER7", "BARKER11", "BARKER13", "FRANK16", "FRANK64"]  # = @waveforms
KEY_TARGET = "target_iq"      # [row, sample]            complex64
KEY_JAMMER = "jammer_iq"      # [row, strategy, sample]  complex64
KEY_RX = "rx_iq"              # [row, strategy, sample]  complex64
ATTR_STRATEGIES = "strategies"        # file-level: ISDRJ, ISPRJ, ISCRJ
ATTR_SNR = "snr_levels_db"            # file-level: 21 levels
N_SNR_LEVELS = 21
SAMPLING_RATE_HZ = 10e6
TARGET_DELAY_SAMPLES = 500

# ---- SUBSET size: train on a small slice only ----
# Each base condition brings all 21 SNR rows.
#   40 per group -> 840 rows/group -> 5,040 rows total = 4.8% of the 105,000
#   (train 3,528 / val 756 / test 756). Raise to 100-200 later to scale up.
BASE_CONDITIONS_PER_GROUP = 40
SEED = 0

# ---- state features (what the jammer "sees" of the intercepted pulse) ----
N_TOKENS = 32     # time frames of the STFT  -> attention sequence length
N_FREQ = 32       # frequency bins per frame -> token width (+2 extra feats)

# ---- reward ----
# "in"  = energy-ratio JSR = 10 log10(E_jammer / E_target). This is EXACTLY the
#         JSR your generator uses (isrj_pilot.calculate_jsr), so use "in" to stay
#         faithful to your project's metric and your stored jammers.
# "out" = post-pulse-compression JSR (matched-filter peak ratio). Only for the
#         synthesised 02b path; not your generator's definition.
REWARD_JSR = "in"

# ---- action space: jamming TYPE x PARAMETERS (built by 02b) ----
# Each action = one (type, slice-width, repetitions) combination. The jammer
# for every action is synthesised from the row's own target pulse, so the best
# action depends on the scenario, not only the waveform.
ACTION_TYPES = ["ISDRJ", "ISPRJ", "ISCRJ"]
ACTION_SLICE_FRACS = [0.04, 0.08, 0.16]   # sampling-slice width / pulse length
ACTION_REPS = [1, 2]                      # retransmissions per sampled slice
# -> 3 x 3 x 2 = 18 actions. Trim a list to shrink the action space.

# ---- cognitive (reactive) radar ----
# Against a plain matched filter the strongest jammer is fixed, so there is
# nothing to adapt. A cognitive radar switches its anti-jamming MODE, and no one
# jamming type beats every mode, so the agent must read the mode and counter it.
REACTIVE_RADAR = True
RADAR_MODES = ["MF", "MMF", "TFB"]     # matched / mismatched / time-freq blanking

# dB added to the base JSR for each (jamming type, radar mode).
# 0 = this type beats this mode; negative = the radar suppresses it.
# Each mode is beaten by exactly one type (a rock-paper-scissors cycle).
# SUPPRESS_DB must be larger than the spread of base JSR across the three
# strategies (check 02's printout - for FRANK64 that spread is ~11 dB), so the
# intended counter really wins each mode. -15 is safe for this dataset.
SUPPRESS_DB = -15.0
TYPE_MODE_DB = {
    "ISDRJ": {"MF": 0.0,         "MMF": SUPPRESS_DB, "TFB": SUPPRESS_DB},
    "ISPRJ": {"MF": SUPPRESS_DB, "MMF": 0.0,         "TFB": SUPPRESS_DB},
    "ISCRJ": {"MF": SUPPRESS_DB, "MMF": SUPPRESS_DB, "TFB": 0.0},
}
# After a type succeeds, the radar switches to this mode next pulse. The cycle
# MF->MMF->TFB->MF forces the agent to switch ISDRJ->ISPRJ->ISCRJ->... in step.
MODE_COUNTER = {"ISDRJ": "MMF", "ISPRJ": "TFB", "ISCRJ": "MF"}
ESCALATE_THRESH_DB = -3.0

# ---- splits (done by base condition so no SNR copy of a test case leaks) ----
TRAIN_FRAC, VAL_FRAC = 0.7, 0.15

# ---- DQN ----
EPISODE_LEN = 10        # pulses per episode (radar hops waveform every pulse)
GAMMA = 0.9             # >0 so the agent plans ahead against the reactive radar
                        # (set 0.0 for a pure contextual bandit if REACTIVE_RADAR=False)
TOTAL_STEPS = 20_000
BATCH = 64
LR = 3e-4
BUFFER = 20_000
WARMUP = 1_000
EPS_START, EPS_END, EPS_DECAY_FRAC = 1.0, 0.05, 0.6
TARGET_TAU = 0.01       # soft target-network update
EVAL_EVERY = 2_000

# ---- model ----
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.1