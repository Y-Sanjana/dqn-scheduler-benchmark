"""Step 2b - Build a subset with a TYPE x PARAMETER action space.

Why this exists: in the plain subset (02) the best strategy depends only on the
radar waveform, so there is almost nothing to adapt to. Here each action is a
(jamming type, slice width, repetitions) combination, and the jammer for every
action is SYNTHESISED from the row's own stored target pulse. Because the
~833 base conditions in a group have different pulses, the matched-filter
response - and therefore the best action - varies from scenario to scenario.

Pipeline per row:
  target pulse  --(ISRJ model, one per action)-->  jammer_a   for a = 0..A-1
  JSR_out[a] = 10 log10( max|MF(jammer_a)|^2 / max|MF(target)|^2 )
  state tokens come from  target + AWGN at the row's SNR  (so SNR shapes the
  state the agent sees).

Output subset_param.npz has the same keys as subset.npz plus action metadata,
so the model / env / train / eval scripts work unchanged (they read n_actions).

    python 02b_build_param_subset.py [dataset.h5] [subset_param.npz]
"""
import sys
import numpy as np
import h5py
import config as C

# import the shared helpers from the plain builder
import importlib.util
_spec = importlib.util.spec_from_file_location("builder", "02_build_subset.py")
builder = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(builder)
to_complex, read_rows, decode_list = builder.to_complex, builder.read_rows, builder.decode_list
power, matched_filter_peak, stft_tokens = builder.power, builder.matched_filter_peak, builder.stft_tokens
estimate_snr_db, detect_snr_order = builder.estimate_snr_db, builder.detect_snr_order


# ---------------------------------------------------------------- ISRJ model
def isrj_variant(target, jtype, w, reps):
    """Synthesise one ISRJ jammer from the intercepted pulse `target`.

    Interrupted sampling: a gate of width `w` samples a slice, the jammer stays
    quiet for `w`, then retransmits. The three types differ in how the stored
    slice is replayed:
      ISDRJ - direct repeat: each slice retransmitted once into the next off-gate.
      ISPRJ - periodic repeat: each slice retransmitted `reps` times, spaced one
              gate period apart -> a comb of false targets.
      ISCRJ - cyclic repeat: slices replayed with a per-slice linear phase ramp
              (cyclic code), which steers the false target off the true delay.
    These are coherent slices of the radar's own waveform, so they compress
    through the matched filter and form deceptive false targets.
    """
    L = len(target)
    w = max(4, int(w))
    period = 2 * w                       # sample w, transmit w
    j = np.zeros(L, np.complex64)
    n_slices = L // period
    for s in range(n_slices):
        a = s * period
        sl = target[a:a + w]             # sampled slice
        if jtype == "ISCRJ":             # cyclic phase ramp across slices
            sl = sl * np.exp(1j * (2 * np.pi * 0.15 * s))
        k_max = reps if jtype in ("ISPRJ", "ISCRJ") else 1
        for k in range(k_max):
            tx = a + w + k * period      # retransmit into following off-gates
            if tx + w > L:
                break
            # later repeats fade (power split across the comb)
            j[tx:tx + w] += (sl / np.sqrt(k_max)).astype(np.complex64)
    # normalise so every action spends the same total energy as a direct repeat
    e = power(j[None])[0]
    if e > 0:
        j *= np.sqrt(power(target[None])[0] / e).astype(np.float32)
    return j


def build_actions():
    acts = []
    for t in C.ACTION_TYPES:
        for f in C.ACTION_SLICE_FRACS:
            for r in C.ACTION_REPS:
                if t == "ISDRJ" and r != C.ACTION_REPS[0]:
                    continue             # reps do nothing for a direct repeat
                acts.append((t, f, r))
    return acts


# ---------------------------------------------------------------- main
def main(h5_path, out_path):
    rng = np.random.default_rng(C.SEED)
    actions = build_actions()
    A = len(actions)
    act_type = np.array([a[0] for a in actions])
    act_frac = np.array([a[1] for a in actions], np.float32)
    act_reps = np.array([a[2] for a in actions], np.int64)
    labels = [f"{t}|w{int(f*100):02d}|r{r}" for t, f, r in actions]
    print(f"action space: {A} actions")
    for i, l in enumerate(labels):
        print(f"  {i:2d}  {l}")

    all_tok, all_out, all_snr, all_est, all_grp, all_base = ([] for _ in range(6))
    with h5py.File(h5_path, "r") as f:
        strategies = decode_list(f.attrs[C.ATTR_STRATEGIES])
        snr_levels = np.asarray(f.attrs[C.ATTR_SNR], float)
        n_lvl = len(snr_levels)
        print(f"\nfile strategies (ignored, we synthesise our own) = {strategies}")

        for gi, gname in enumerate(C.GROUPS):
            g = f[gname]
            L = g[C.KEY_TARGET].shape[1]
            print(f"\n[{gname}] samples={L}")
            order, n_base = detect_snr_order(g, snr_levels, rng)
            bases = np.sort(rng.choice(n_base, size=min(C.BASE_CONDITIONS_PER_GROUP, n_base),
                                       replace=False))
            lvl = np.arange(n_lvl)
            rows = ((bases[:, None] * n_lvl + lvl[None, :]).ravel() if order == "fastest"
                    else (lvl[None, :] * n_base + bases[:, None]).ravel())
            base_id = np.repeat(bases, n_lvl)
            snr = np.tile(snr_levels, len(bases)).astype(np.float32)

            nfft = 1 << int(np.ceil(np.log2(2 * L)))
            chunk = max(2, int(1.5e6 // L))
            for s in range(0, len(rows), chunk):
                r = rows[s:s + chunk]
                tgt = read_rows(g[C.KEY_TARGET], r)                 # [b, L]
                b = len(r)
                # synthesise all actions for all rows in the chunk
                jam = np.zeros((b, A, L), np.complex64)
                for ai, (t, fr, rp) in enumerate(actions):
                    w = fr * L
                    for bi in range(b):
                        jam[bi, ai] = isrj_variant(tgt[bi], t, w, rp)
                p_t = matched_filter_peak(tgt, tgt, nfft)           # [b]
                p_j = matched_filter_peak(jam, tgt[:, None, :], nfft)  # [b, A]
                jsr_out = (10 * np.log10(p_j / p_t[:, None])).astype(np.float32)
                all_out.append(jsr_out)
                # state = target + AWGN at the row's SNR
                sl = snr[s:s + chunk]
                sig = (np.abs(tgt) ** 2).mean(-1, keepdims=True) + 1e-20
                nstd = np.sqrt(sig / (10 ** (sl[:, None] / 10)) / 2)
                noise = nstd * (rng.standard_normal(tgt.shape) + 1j * rng.standard_normal(tgt.shape))
                rx = (tgt + noise).astype(np.complex64)
                all_tok.append(stft_tokens(rx))
                all_est.append(estimate_snr_db(tgt, np.zeros_like(tgt), rx))
                print(f"    {min(s + chunk, len(rows))}/{len(rows)} rows", end="\r")
            print()
            all_snr.append(snr); all_grp.append(np.full(len(rows), gi)); all_base.append(base_id)

    tokens = np.concatenate(all_tok)
    jsr_out = np.concatenate(all_out)
    snr = np.concatenate(all_snr); snr_est = np.concatenate(all_est).astype(np.float32)
    grp = np.concatenate(all_grp); base = np.concatenate(all_base)

    # split by (group, base) so no SNR copy leaks across splits
    split = np.zeros(len(grp), np.int8)
    for gi in np.unique(grp):
        bb = np.unique(base[grp == gi]); rng.shuffle(bb)
        ntr = int(round(C.TRAIN_FRAC * len(bb))); nva = int(round(C.VAL_FRAC * len(bb)))
        split[(grp == gi) & np.isin(base, bb[ntr:ntr + nva])] = 1
        split[(grp == gi) & np.isin(base, bb[ntr + nva:])] = 2

    np.savez_compressed(out_path, tokens=tokens, jsr_out=jsr_out, jsr_in=jsr_out,
                        snr=snr, snr_est=snr_est, group=grp, base=base, split=split,
                        groups=np.array(C.GROUPS), strategies=np.array(labels),
                        act_type=act_type, act_frac=act_frac, act_reps=act_reps)

    # ---- diversity report: this is the whole point, so inspect it
    print(f"\nSaved {out_path}: {len(grp)} rows, {A} actions, tokens {tokens.shape}")
    print("split sizes (train/val/test):", np.bincount(split, minlength=3).tolist())
    best = jsr_out.argmax(1)
    print(f"\nHow many DISTINCT best-actions appear within each waveform "
          f"(>1 means the choice depends on the scenario, not just the waveform):")
    for gi, gname in enumerate(C.GROUPS):
        m = grp == gi
        u, cnt = np.unique(best[m], return_counts=True)
        top = sorted(zip(cnt, u), reverse=True)[:3]
        share = ", ".join(f"{labels[a]}:{c/m.sum():.0%}" for c, a in top)
        print(f"  {gname:9s} {len(u)} distinct best-actions | top: {share}")
    # how much adaptation can win over the best single fixed action
    fixed = jsr_out.reshape(-1, A).mean(0).argmax()
    gain = jsr_out.max(1).mean() - jsr_out[:, fixed].mean()
    print(f"\noracle mean JSR_out = {jsr_out.max(1).mean():.2f} dB | "
          f"best fixed action ({labels[fixed]}) = {jsr_out[:, fixed].mean():.2f} dB | "
          f"max adaptation gain = {gain:.2f} dB")
    print("If distinct best-actions > 1 for several waveforms and the gain is a few dB,"
          " the RL agent has a real decision to make.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.H5_PATH,
         sys.argv[2] if len(sys.argv) > 2 else "subset_param.npz")