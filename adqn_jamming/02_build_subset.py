"""Step 2 - Build a small, CPU-friendly subset with states and rewards.

For each waveform group this script:
  1. Works out how rows map to SNR (your file has no per-row SNR field), by
     estimating SNR from the traces and testing both possible orderings.
  2. Picks BASE_CONDITIONS_PER_GROUP base conditions x all 21 SNR levels.
  3. Builds the agent's STATE from the intercepted pulse only
     (rx - jammer = target echo + noise), as STFT tokens for the attention.
  4. Computes the REWARD table, one JSR value per strategy:
        JSR_in  = 10 log10( P_jammer / P_target )                 (raw)
        JSR_out = 10 log10( max|MF(jammer)|^2 / max|MF(target)|^2 ) (after
                  pulse compression, the target trace is the matched filter)
  5. Splits train/val/test by base condition (no SNR copy leaks across).

Output: subset.npz (a few MB). The raw IQ is never held in RAM all at once.

    python 02_build_subset.py path/to/isrj_dataset.h5 [subset.npz]
"""
import sys
import numpy as np
import h5py
import config as C


# ---------------------------------------------------------------- IO helpers
def to_complex(a):
    """Accept complex, compound (r,i)/(real,imag), or trailing-axis-2 storage."""
    if np.iscomplexobj(a):
        return a.astype(np.complex64)
    if a.dtype.names:
        n = a.dtype.names
        re, im = (("r", "i") if "r" in n else ("real", "imag"))
        return (a[re] + 1j * a[im]).astype(np.complex64)
    if a.shape[-1] == 2:
        return (a[..., 0] + 1j * a[..., 1]).astype(np.complex64)
    raise ValueError(f"Cannot interpret IQ dtype {a.dtype} shape {a.shape}")


def read_rows(dset, rows):
    rows = np.asarray(rows)
    order = np.argsort(rows)
    data = to_complex(dset[rows[order].tolist()])   # h5py needs increasing idx
    out = np.empty_like(data)
    out[order] = data
    return out


def decode_list(v):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in np.ravel(v)]


# ---------------------------------------------------------------- physics
def power(x):
    return np.mean(np.abs(x) ** 2, axis=-1) + 1e-20


def estimate_snr_db(tgt, jam0, rx0):
    noise = rx0 - tgt - jam0
    # signal power measured only where the echo exists (non-zero samples)
    mask = np.abs(tgt) > 1e-6 * np.abs(tgt).max(axis=-1, keepdims=True)
    ps = (np.abs(tgt) ** 2 * mask).sum(-1) / np.maximum(mask.sum(-1), 1)
    return 10 * np.log10(ps / power(noise))


def matched_filter_peak(x, ref, nfft):
    X = np.fft.fft(x, nfft, axis=-1)
    R = np.fft.fft(ref, nfft, axis=-1)
    y = np.fft.ifft(X * np.conj(R), axis=-1)
    return np.max(np.abs(y) ** 2, axis=-1)


def jsr_tables(tgt, jam):
    """tgt [B,L], jam [B,S,L] -> (jsr_in [B,S], jsr_out [B,S]) in dB."""
    L = tgt.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    jsr_in = 10 * np.log10(power(jam) / power(tgt)[:, None])
    p_t = matched_filter_peak(tgt, tgt, nfft)
    p_j = matched_filter_peak(jam, tgt[:, None, :], nfft)
    jsr_out = 10 * np.log10(p_j / p_t[:, None])
    return jsr_in.astype(np.float32), jsr_out.astype(np.float32)


def stft_tokens(x, n_tok=C.N_TOKENS, n_freq=C.N_FREQ):
    """x [B,L] complex -> tokens [B, n_tok, n_freq+2] float32.
    Per time frame: pooled log-magnitude spectrum, frame log-power and
    phase-jump spread (helps separate Barker/Frank phase codes)."""
    B, L = x.shape
    fl = L // n_tok
    fr = x[:, : fl * n_tok].reshape(B, n_tok, fl)
    k = max(1, int(np.ceil(fl / n_freq)))               # bins pooled per output bin
    spec = np.abs(np.fft.fftshift(np.fft.fft(fr, n=k * n_freq, axis=-1), axes=-1))
    spec = spec.reshape(B, n_tok, n_freq, k).mean(-1)
    logspec = np.log10(spec + 1e-9)
    logspec -= logspec.max(axis=(1, 2), keepdims=True)          # per-trace norm
    logpow = np.log10(power(fr) + 1e-12)
    logpow -= logpow.max(axis=1, keepdims=True)
    dphi = np.angle(fr[..., 1:] * np.conj(fr[..., :-1]))
    phase_spread = dphi.std(-1) / np.pi
    tok = np.concatenate([logspec, logpow[..., None], phase_spread[..., None]], -1)
    return tok.astype(np.float32)


# ---------------------------------------------------------------- main
def detect_snr_order(g, snr_levels, rng, n_probe=240):
    n_rows = g[C.KEY_TARGET].shape[0]
    n_lvl = len(snr_levels)
    n_base = n_rows // n_lvl
    rows = np.sort(rng.choice(n_base * n_lvl, size=min(n_probe, n_base * n_lvl),
                              replace=False))
    tgt = read_rows(g[C.KEY_TARGET], rows)
    jam0 = read_rows(g[C.KEY_JAMMER], rows)[:, 0]
    rx0 = read_rows(g[C.KEY_RX], rows)[:, 0]
    est = estimate_snr_db(tgt, jam0, rx0)
    hyp = {"snr_fastest (row % 21)": snr_levels[rows % n_lvl],
           "snr_blocks (row // n_base)": snr_levels[np.minimum(rows // n_base, n_lvl - 1)]}
    scores = {k: np.corrcoef(est, v)[0, 1] for k, v in hyp.items()}
    best = max(scores, key=scores.get)
    print(f"    SNR ordering check (corr with estimated SNR): "
          + ", ".join(f"{k}: {s:+.3f}" for k, s in scores.items()) + f"  -> {best}")
    if scores[best] < 0.8:
        print("    WARNING: neither ordering fits well - check how rows were written.")
    return ("fastest" if best.startswith("snr_fastest") else "blocks"), n_base


def main(h5_path, out_path):
    rng = np.random.default_rng(C.SEED)
    all_tok, all_in, all_out, all_snr, all_est, all_grp, all_base = ([] for _ in range(7))
    with h5py.File(h5_path, "r") as f:
        strategies = decode_list(f.attrs[C.ATTR_STRATEGIES]) if C.ATTR_STRATEGIES in f.attrs \
            else decode_list(f[C.GROUPS[0]].attrs[C.ATTR_STRATEGIES])
        snr_levels = np.asarray(f.attrs[C.ATTR_SNR], dtype=float)
        n_lvl = len(snr_levels)
        print(f"strategies = {strategies}\nSNR levels = {snr_levels.tolist()}")

        for gi, gname in enumerate(C.GROUPS):
            g = f[gname]
            L = g[C.KEY_TARGET].shape[1]
            print(f"\n[{gname}] rows={g[C.KEY_TARGET].shape[0]}  samples={L}")
            order, n_base = detect_snr_order(g, snr_levels, rng)
            bases = np.sort(rng.choice(n_base, size=min(C.BASE_CONDITIONS_PER_GROUP, n_base),
                                       replace=False))
            lvl = np.arange(n_lvl)
            if order == "fastest":
                rows = (bases[:, None] * n_lvl + lvl[None, :]).ravel()
            else:
                rows = (lvl[None, :] * n_base + bases[:, None]).ravel()
            base_id = np.repeat(bases, n_lvl)
            snr = np.tile(snr_levels, len(bases))

            chunk = max(4, int(2e6 // L))           # keep RAM low on long traces
            for s in range(0, len(rows), chunk):
                r = rows[s:s + chunk]
                tgt = read_rows(g[C.KEY_TARGET], r)
                jam = read_rows(g[C.KEY_JAMMER], r)
                rx = read_rows(g[C.KEY_RX], r)
                intercepted = rx[:, 0] - jam[:, 0]          # echo + noise
                all_tok.append(stft_tokens(intercepted))
                ji, jo = jsr_tables(tgt, jam)
                all_in.append(ji); all_out.append(jo)
                all_est.append(estimate_snr_db(tgt, jam[:, 0], rx[:, 0]))
                print(f"    {min(s + chunk, len(rows))}/{len(rows)} rows", end="\r")
            print()
            all_snr.append(snr); all_grp.append(np.full(len(rows), gi)); all_base.append(base_id)

    tokens = np.concatenate(all_tok); jsr_in = np.concatenate(all_in)
    jsr_out = np.concatenate(all_out); snr = np.concatenate(all_snr).astype(np.float32)
    snr_est = np.concatenate(all_est).astype(np.float32)
    grp = np.concatenate(all_grp); base = np.concatenate(all_base)

    # split by (group, base condition)
    split = np.zeros(len(grp), dtype=np.int8)       # 0 train, 1 val, 2 test
    for gi in np.unique(grp):
        b = np.unique(base[grp == gi]); rng.shuffle(b)
        n_tr = int(round(C.TRAIN_FRAC * len(b))); n_va = int(round(C.VAL_FRAC * len(b)))
        split[(grp == gi) & np.isin(base, b[n_tr:n_tr + n_va])] = 1
        split[(grp == gi) & np.isin(base, b[n_tr + n_va:])] = 2

    np.savez_compressed(out_path, tokens=tokens, jsr_in=jsr_in, jsr_out=jsr_out,
                        snr=snr, snr_est=snr_est, group=grp, base=base, split=split,
                        groups=np.array(C.GROUPS), strategies=np.array(strategies))

    # ---- sanity report
    print(f"\nSaved {out_path}: {len(grp)} rows, tokens {tokens.shape}")
    print("split sizes (train/val/test):", np.bincount(split, minlength=3).tolist())
    for name, tab in (("JSR_in", jsr_in), ("JSR_out", jsr_out)):
        print(f"\n{name} mean dB per strategy, and how often each is the best:")
        for gi, gname in enumerate(C.GROUPS):
            m = grp == gi
            best = np.bincount(tab[m].argmax(1), minlength=tab.shape[1])
            print(f"  {gname:9s} mean=[{', '.join(f'{v:6.2f}' for v in tab[m].mean(0))}]  "
                  f"best-count={best.tolist()}")
    print("\nIf one strategy is best almost everywhere, the agent has little to learn;"
          " see README 'If the best action never changes'.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.H5_PATH,
         sys.argv[2] if len(sys.argv) > 2 else C.SUBSET_PATH)