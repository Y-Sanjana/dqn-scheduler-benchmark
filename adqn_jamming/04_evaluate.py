"""Step 4 - Evaluate on the held-out TEST split and make the report plots.

    python 04_evaluate.py [subset.npz] [run_dir]

Prints mean JSR per waveform for ADQN vs random / each fixed strategy /
oracle, and saves:
    run_dir/jsr_vs_snr.png      JSR vs SNR curves
    run_dir/jsr_by_waveform.png bar chart per radar waveform
    run_dir/training_curve.png  validation JSR during training
    run_dir/attention.png       attention weights over STFT time frames
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from adqn_model import AttentionDuelingDQN
from jamming_env import JammingEnv


def make_reactive_env(data, ck, split=2, seed=123):
    act_type = [str(t) for t in data["act_type"]] if "act_type" in data \
        else [str(s) for s in data["strategies"]]
    return JammingEnv(data, split, ck["reward_key"], episode_len=C.EPISODE_LEN,
                      norm=ck["norm"], reactive=C.REACTIVE_RADAR, act_type=act_type,
                      radar_modes=C.RADAR_MODES, type_mode_db=C.TYPE_MODE_DB,
                      mode_counter=C.MODE_COUNTER, escalate_thresh_db=C.ESCALATE_THRESH_DB,
                      seed=seed)


@torch.no_grad()
def episodic_jsr(net, data, ck, n_episodes=400, seed=123):
    """Multi-pulse rollout vs the cognitive radar. A fixed policy gets hard-
    countered once the radar switches mode; ADQN reads the mode and switches
    jamming type. Returns mean per-pulse JSR (dB) for each policy."""
    env = make_reactive_env(data, ck, seed=seed)
    fixed_a = int(env.jsr.mean(0).argmax())
    fixed_name = env.act_type[fixed_a]

    def run(pol):
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_episodes):
            s, c = env.reset(); done = False
            while not done:
                if pol == "adqn":
                    a = int(net(torch.from_numpy(s)[None], torch.from_numpy(c)[None]).argmax())
                elif pol == "fixed":
                    a = fixed_a
                else:
                    a = int(rng.integers(env.n_actions))
                s, c, _, done, info = env.step(a)
                vals.append(info["jsr_db"])
        return float(np.mean(vals))

    return {"ADQN": run("adqn"), "Best-fixed": run("fixed"), "Random": run("random")}, fixed_name


def main(npz_path, run_dir):
    data = dict(np.load(npz_path))
    ck = torch.load(os.path.join(run_dir, "best.pt"), weights_only=False)
    net = AttentionDuelingDQN(ck["T"], ck["F"], ck["ctx_dim"], ck["n_actions"], **ck["kw"])
    net.load_state_dict(ck["model"]); net.eval()
    env = make_reactive_env(data, ck)      # same ctx layout as training; static table uses mode=MF
    strategies, groups = ck["strategies"], [str(g) for g in data["groups"]]

    tok, ctx = env.all_states()
    with torch.no_grad():
        a = net(torch.from_numpy(tok), torch.from_numpy(ctx)).argmax(1).numpy()
        attn = net.last_attn.numpy()
    J = env.jsr
    fixed_a = int(J.mean(0).argmax())
    policies = {"ADQN": J[np.arange(len(a)), a], "Random": J.mean(1),
                f"Best-fixed": J[:, fixed_a], "Oracle": J.max(1)}

    print(f"TEST rows = {len(a)}   reward = {ck['reward_key']}   actions = {len(strategies)}"
          f"   checkpoint step {ck['step']}")
    print(f"best-action accuracy = {(a == J.argmax(1)).mean():.2%}   "
          f"(best single fixed action = {strategies[fixed_a]})")
    print("\nStatic per-pulse JSR (dB), each pulse judged on its own:")
    hdr = f"{'waveform':10s}" + "".join(f"{p:>14s}" for p in policies)
    print(hdr); print("-" * len(hdr))
    for gi, g in enumerate(groups):
        m = env.group == gi
        print(f"{g:10s}" + "".join(f"{v[m].mean():14.2f}" for v in policies.values()))
    print(f"{'ALL':10s}" + "".join(f"{v.mean():14.2f}" for v in policies.values()))

    # ---- episodic evaluation under the reactive radar (where RL matters)
    if "act_type" in data and C.REACTIVE_RADAR:
        ep, fixed_name = episodic_jsr(net, data, ck)
        print("\nEpisodic mean JSR (dB) vs a REACTIVE radar, over "
              f"{C.EPISODE_LEN}-pulse episodes (this is the RL payoff):")
        for k, v in ep.items():
            print(f"  {k:12s} {v:7.2f}")
        print(f"  (best-fixed repeats '{fixed_name}', so the radar adapts to it; "
              f"ADQN can switch type to stay ahead)")

    print("\nADQN action-choice spread per waveform (top 3 actions):")
    for gi, g in enumerate(groups):
        m = env.group == gi
        cnt = np.bincount(a[m], minlength=len(strategies))
        top = np.argsort(cnt)[::-1][:3]
        print(f"  {g:10s} " + ", ".join(f"{strategies[i]}:{cnt[i]}" for i in top if cnt[i]))

    # ---- JSR vs SNR
    snrs = np.unique(env.snr)
    plt.figure(figsize=(7, 4.5))
    for name, v in policies.items():
        style = "-o" if name == "ADQN" else ("k--" if name == "Oracle" else ":")
        plt.plot(snrs, [v[env.snr == s].mean() for s in snrs], style, label=name, ms=3)
    plt.xlabel("SNR (dB)"); plt.ylabel(f"Mean JSR (dB) [{ck['reward_key']}]")
    plt.title("Test set: JSR vs SNR"); plt.grid(alpha=.3); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(run_dir, "jsr_vs_snr.png"), dpi=150)

    # ---- per waveform bars
    plt.figure(figsize=(9, 4.5))
    names = list(policies); width = 0.8 / len(names); x = np.arange(len(groups))
    for k, n in enumerate(names):
        plt.bar(x + k * width, [policies[n][env.group == gi].mean() for gi in range(len(groups))],
                width, label=n)
    plt.xticks(x + 0.4 - width / 2, groups); plt.ylabel("Mean JSR (dB)")
    plt.title("Test set: JSR by radar waveform"); plt.legend(fontsize=8); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(run_dir, "jsr_by_waveform.png"), dpi=150)

    # ---- training curve
    log = np.genfromtxt(os.path.join(run_dir, "train_log.csv"), delimiter=",", names=True)
    log = np.atleast_1d(log)
    plt.figure(figsize=(7, 4))
    plt.plot(log["step"], log["val_mean_jsr_db"], "-o", ms=3, label="ADQN (val)")
    plt.plot(log["step"], log["val_oracle_db"], "k--", label="Oracle (val)")
    plt.xlabel("training step"); plt.ylabel("Mean JSR (dB)"); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(run_dir, "training_curve.png"), dpi=150)

    # ---- attention: mean weight per time frame, per waveform
    plt.figure(figsize=(7, 4))
    for gi, g in enumerate(groups):
        m = env.group == gi
        if m.any():
            plt.plot(attn[m].mean(0), label=g)
    plt.xlabel("STFT time frame (token)"); plt.ylabel("mean attention weight")
    plt.title("Where the agent looks in the intercepted pulse"); plt.legend(fontsize=8)
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(run_dir, "attention.png"), dpi=150)
    print(f"\nplots saved in {run_dir}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.SUBSET_PATH,
         sys.argv[2] if len(sys.argv) > 2 else C.RUN_DIR)