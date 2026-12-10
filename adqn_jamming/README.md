# Attention Dueling DQN for adaptive ISRJ waveform selection: small-subset training

## Step 0: Set up (once)
```bash
python -m venv venv
venv\Scripts\activate            # Windows   |   source venv/bin/activate  (Linux/Mac)
pip install torch h5py numpy scipy matplotlib
```

## Step 1: Inspect the HDF5 file
```bash
python 01_inspect_h5.py path/to/isrj_dataset.h5
```
Check that the group names, `target_iq` / `jammer_iq` / `rx_iq` and the `strategies` and
`snr_levels_db` attributes match the names in `config.py`. If any name differs, edit `config.py`.

## Step 2: Build the small subset (states + reward table)
```bash
python 02_build_subset.py path/to/isrj_dataset.h5 subset.npz
```
* Defaults: 40 base conditions × 21 SNR levels × 6 waveforms ≈ **5,040 rows**.
  Change `BASE_CONDITIONS_PER_GROUP` to make the subset bigger or smaller.
* **SNR ordering:** the file has no per-row SNR, so the script estimates SNR from
  `rx − target − jammer` and tests both orderings ("row % 21" vs "blocks of 21").
  Read the printed correlation. It should be close to +1 for one ordering. If both are low,
  stop and check how your MATLAB/Python writer saved the rows.
* **State** (what a real jammer can see): intercepted pulse = `rx − jammer` (echo + noise),
  turned into 32 STFT time-frame tokens. These tokens are the sequence the attention runs over.
* **Reward:** JSR of each strategy, computed from your IQ:
  * `JSR_in = 10·log10(P_jammer / P_target)`
  * `JSR_out = 10·log10(max|MF(jammer)|² / max|MF(target)|²)`. This is the JSR after pulse
    compression, which is the one that matters for deception. It is the default (`REWARD_JSR = "out"`).
* At the end the script prints which strategy is best for each waveform.
  **Look at this before you train** (see the troubleshooting section below).

## Step 3: Train
```bash
python 03_train_adqn.py subset.npz runs/adqn_subset
```
* MDP: each episode is 10 intercepted pulses. The frequency-agile radar hops to a random
  waveform/SNR on every pulse. Action = one of {ISDRJ, ISPRJ, ISCRJ}.
  Reward = standardised JSR in dB.
* Network: STFT tokens → 2-layer multi-head self-attention → attention pooling → [+ SNR estimate,
  previous action, previous reward] → dueling heads, with **Q = V + A − mean(A)**.
* Training: Double-DQN targets, Huber loss, replay buffer, ε-greedy 1.0 → 0.05, soft target updates.
* Every 2,000 steps the script prints the validation mean JSR next to the oracle, and saves `best.pt`.
* CPU time: about 1.5–2 min per 1,000 steps on 2 cores, so the default 20,000 steps takes
  about 20–40 min on a typical laptop.

## Step 4: Evaluate on the held-out test split
```bash
python 04_evaluate.py subset.npz runs/adqn_subset
```
This prints a table per waveform comparing **ADQN** against **Random**, **Always-ISDRJ/ISPRJ/ISCRJ**
and the **Oracle** (best possible). It also saves `jsr_vs_snr.png`, `jsr_by_waveform.png`,
`training_curve.png` and `attention.png`.

**The baseline to beat is the best fixed strategy, not Random.** The claim "adaptive selection
maximises JSR" holds only if ADQN beats the best "Always-X" column and moves towards the Oracle.

## Step 5: Tune (edit `config.py`, then rerun step 3)
| Symptom | What to try |
|---|---|
| Validation JSR still rising at the end | `TOTAL_STEPS = 40_000` |
| Loss unstable / JSR jumping around | `LR = 1e-4`, `TARGET_TAU = 0.005` |
| Training JSR goes up but validation doesn't (overfitting) | `DROPOUT = 0.2`, or a bigger subset |
| Too slow | `N_LAYERS = 1`, `N_TOKENS = 16` (then rebuild the subset) |

Keep a note of each run. The ablation table in your report should compare: full model,
no attention (`N_LAYERS = 0`), and no dueling.

## Step 6: Scale up
Raise `BASE_CONDITIONS_PER_GROUP` (for example 200, then all ~833), rebuild the subset and retrain.

## Notes for the report
* **If the best action never changes** (one strategy wins for almost every row), the agent has
  nothing to adapt to. This shows up in the step 2 printout. Typical causes: all three strategies
  were generated with equal jammer power and no parameter variation. Fix it in your generator by
  varying slice width, repetition count, phase/frequency shift, and so on.
* **Type + parameters action space:** your file stores no per-row jamming parameters, so here the
  action is the strategy only (3 actions). To get type × parameter actions, regenerate the jammer
  for a parameter grid (for example 3 types × 3 slice widths × 2 repetition counts = 18 actions).
  Save one JSR column per combination, so `jsr_out` becomes `[N, 18]`. The env and the model read
  `n_actions` from the table, so they work without other changes.
* `GAMMA = 0` because in this offline setup the next radar pulse does not depend on the jammer's
  choice, which makes it a contextual bandit. If you later model a radar that reacts to jamming
  (for example it switches waveform after it detects deception), set `GAMMA = 0.9`.
