"""Step 3 - Train the Attention Dueling (Double) DQN on the subset.

    python 03_train_adqn.py [subset.npz] [run_dir]

Writes run_dir/best.pt (best validation mean JSR), run_dir/last.pt and
run_dir/train_log.csv.
"""
import csv
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import config as C
from adqn_model import AttentionDuelingDQN
from jamming_env import JammingEnv


class Replay:
    def __init__(self, cap, tok_shape, ctx_dim):
        self.tok = np.zeros((cap, *tok_shape), np.float32)
        self.ctx = np.zeros((cap, ctx_dim), np.float32)
        self.ntok = np.zeros_like(self.tok)
        self.nctx = np.zeros_like(self.ctx)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, s, c, a, r, s2, c2, d):
        j = self.i
        self.tok[j], self.ctx[j], self.a[j], self.r[j] = s, c, a, r
        self.ntok[j], self.nctx[j], self.d[j] = s2, c2, d
        self.i = (j + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        k = rng.integers(self.n, size=b)
        t = lambda x: torch.from_numpy(x[k])
        return t(self.tok), t(self.ctx), t(self.a), t(self.r), t(self.ntok), t(self.nctx), t(self.d)


@torch.no_grad()
def episodic_mean_jsr(net, env, policy="adqn", n_episodes=200):
    """Mean per-pulse JSR (dB) over episodes against the cognitive radar."""
    net.eval()
    fixed_a = int(env.jsr.mean(0).argmax())
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_episodes):
        s, c = env.reset(); done = False
        while not done:
            if policy == "adqn":
                a = int(net(torch.from_numpy(s)[None], torch.from_numpy(c)[None]).argmax())
            elif policy == "fixed":
                a = fixed_a
            else:
                a = int(rng.integers(env.n_actions))
            s, c, _, done, info = env.step(a)
            vals.append(info["jsr_db"])
    net.train()
    return float(np.mean(vals))


@torch.no_grad()
def evaluate(net, env):
    """Validation = episodic JSR vs the cognitive radar (the metric we care
    about), with fixed/random/oracle for reference."""
    net.eval()
    adqn = episodic_mean_jsr(net, env, "adqn")
    fixed = episodic_mean_jsr(net, env, "fixed")
    rnd = episodic_mean_jsr(net, env, "random")
    # oracle: best action for the mode seen each step, averaged over the modes
    oracle = float(np.mean([(env.jsr + env.E[:, m]).max(1).mean()
                            for m in range(env.n_modes)])) if env.reactive \
        else float(env.jsr.max(1).mean())
    # greedy action spread (static, mode=MF) just to watch it move
    tok, ctx = env.all_states()
    a = net(torch.from_numpy(tok), torch.from_numpy(ctx)).argmax(1).numpy()
    net.train()
    return {"mean_jsr": adqn, "oracle_jsr": oracle, "fixed_jsr": fixed, "random_jsr": rnd,
            "acc_best": 0.0, "action_hist": np.bincount(a, minlength=env.n_actions).tolist()}


def main(npz_path, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(C.SEED)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rng = np.random.default_rng(C.SEED)
    data = dict(np.load(npz_path))
    key = "jsr_out" if C.REWARD_JSR == "out" else "jsr_in"

    # per-action jamming type: explicit (02b) or the strategy names themselves (02)
    act_type = [str(t) for t in data["act_type"]] if "act_type" in data \
        else [str(s) for s in data["strategies"]]
    rkw = dict(reactive=C.REACTIVE_RADAR, act_type=act_type, radar_modes=C.RADAR_MODES,
               type_mode_db=C.TYPE_MODE_DB, mode_counter=C.MODE_COUNTER,
               escalate_thresh_db=C.ESCALATE_THRESH_DB)
    train_env = JammingEnv(data, 0, key, C.EPISODE_LEN, seed=C.SEED, **rkw)
    norm = (train_env.mu, train_env.sd)
    val_env = JammingEnv(data, 1, key, C.EPISODE_LEN, norm=norm, seed=C.SEED + 1, **rkw)
    T, Fdim = train_env.tokens.shape[1:]
    nA, ctx_dim = train_env.n_actions, train_env.ctx_dim
    strategies = [str(s) for s in data["strategies"]]

    fixed_best = int(train_env.jsr.mean(0).argmax())
    print(f"train rows={len(train_env.tokens)}  val rows={len(val_env.tokens)}  "
          f"actions={len(strategies)}  modes={C.RADAR_MODES if C.REACTIVE_RADAR else ['none']}")
    print(f"best single fixed action = {strategies[fixed_best]}")

    kw = dict(d_model=C.D_MODEL, n_heads=C.N_HEADS, n_layers=C.N_LAYERS, dropout=C.DROPOUT)
    net = AttentionDuelingDQN(T, Fdim, ctx_dim, nA, **kw)
    tgt = AttentionDuelingDQN(T, Fdim, ctx_dim, nA, **kw)
    tgt.load_state_dict(net.state_dict()); tgt.eval()
    opt = torch.optim.Adam(net.parameters(), lr=C.LR)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}")

    buf = Replay(C.BUFFER, (T, Fdim), ctx_dim)
    s, c = train_env.reset()
    best, ep_ret, ep_rets, losses = -1e9, 0.0, [], []
    log = open(os.path.join(run_dir, "train_log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "epsilon", "loss", "train_ep_return", "val_mean_jsr_db",
                "val_oracle_db", "val_fixed_db"])
    t0 = time.time()

    for step in range(1, C.TOTAL_STEPS + 1):
        frac = min(1.0, step / (C.EPS_DECAY_FRAC * C.TOTAL_STEPS))
        eps = C.EPS_START + frac * (C.EPS_END - C.EPS_START)
        if rng.random() < eps:
            a = int(rng.integers(nA))
        else:
            with torch.no_grad():
                a = int(net(torch.from_numpy(s)[None], torch.from_numpy(c)[None]).argmax())
        s2, c2, r, done, _ = train_env.step(a)
        buf.add(s, c, a, r, s2, c2, float(done))
        ep_ret += r
        s, c = (train_env.reset() if done else (s2, c2))
        if done:
            ep_rets.append(ep_ret); ep_ret = 0.0

        if buf.n >= C.WARMUP:
            S, Cc, A, R, S2, C2, D = buf.sample(C.BATCH, rng)
            q = net(S, Cc).gather(1, A[:, None]).squeeze(1)
            with torch.no_grad():                      # Double DQN target
                a2 = net(S2, C2).argmax(1, keepdim=True)
                q2 = tgt(S2, C2).gather(1, a2).squeeze(1)
                y = R + C.GAMMA * (1 - D) * q2
            loss = F.smooth_l1_loss(q, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            losses.append(loss.item())
            with torch.no_grad():                      # soft target update
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - C.TARGET_TAU).add_(C.TARGET_TAU * p)

        if step % C.EVAL_EVERY == 0:
            ev = evaluate(net, val_env)
            ml = np.mean(losses[-500:]) if losses else float("nan")
            er = np.mean(ep_rets[-50:]) if ep_rets else float("nan")
            w.writerow([step, round(eps, 3), ml, er, ev["mean_jsr"], ev["oracle_jsr"],
                        ev["fixed_jsr"]]); log.flush()
            print(f"step {step:6d} | eps {eps:.2f} | loss {ml:.4f} | "
                  f"val JSR {ev['mean_jsr']:.2f} dB (fixed {ev['fixed_jsr']:.2f}, "
                  f"random {ev['random_jsr']:.2f}, oracle {ev['oracle_jsr']:.2f}) | "
                  f"actions {ev['action_hist']} | {time.time() - t0:.0f}s")
            ckpt = {"model": net.state_dict(), "kw": kw, "T": T, "F": Fdim, "ctx_dim": ctx_dim,
                    "n_actions": nA, "norm": norm, "reward_key": key,
                    "strategies": strategies, "step": step}
            torch.save(ckpt, os.path.join(run_dir, "last.pt"))
            if ev["mean_jsr"] > best:
                best = ev["mean_jsr"]
                torch.save(ckpt, os.path.join(run_dir, "best.pt"))
    log.close()
    print(f"done. best val mean JSR = {best:.2f} dB  -> {run_dir}/best.pt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.SUBSET_PATH,
         sys.argv[2] if len(sys.argv) > 2 else C.RUN_DIR)