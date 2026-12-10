"""Jamming environment against a COGNITIVE (reactive) radar.

Why a cognitive radar: against a plain matched filter the strongest false
target always wins, so the best jammer is fixed and there is nothing to adapt.
A cognitive radar instead switches its anti-jamming processing (its "mode") in
response to what it sees. No single jamming type beats every mode, so the agent
has to read the radar's current mode and pick the jamming type that counters it
- and because the radar changes mode after each successful jam, the agent must
keep switching. That is the decision the Attention Dueling DQN learns.

Radar modes (configurable in config.py):
  MF  - matched filter               beaten by ISDRJ (strongest single peak)
  MMF - mismatched / sidelobe filter  beaten by ISPRJ (distributed comb)
  TFB - time-frequency blanking       beaten by ISCRJ (phase-steered target)
TYPE_MODE_DB[type][mode] is the dB added to the base JSR: 0 if that type beats
that mode, negative if the radar suppresses it. The winning type for each mode
forms a cycle, so a fixed strategy gets hard-countered while the agent cycles.

Each pulse:
  state  = STFT tokens of the intercepted pulse (echo + noise)
  context= [SNR_est/20, one-hot prev action, prev reward, one-hot radar mode]
  action = a (jamming type, slice width, repetitions) combination
  reward = standardised ( base_JSR[row, action] + TYPE_MODE_DB[type][mode] )
After the step the radar updates its mode (see _update_mode).
"""
import numpy as np


class JammingEnv:
    def __init__(self, data, split, reward_key="jsr_out", episode_len=10,
                 norm=None, seed=0, reactive=False, act_type=None,
                 radar_modes=None, type_mode_db=None, mode_counter=None,
                 escalate_thresh_db=-3.0):
        m = data["split"] == split
        self.tokens = data["tokens"][m]
        self.jsr = data[reward_key][m]                 # [N, n_actions] base JSR dB
        self.snr_est = data["snr_est"][m]
        self.snr = data["snr"][m]
        self.group = data["group"][m]
        self.n_actions = self.jsr.shape[1]
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)
        self.mu, self.sd = norm if norm is not None else (self.jsr.mean(), self.jsr.std() + 1e-6)

        # ---- cognitive radar setup ----
        self.reactive = reactive
        self.modes = list(radar_modes) if radar_modes else ["MF"]
        self.n_modes = len(self.modes)
        self.escalate_thresh = escalate_thresh_db
        # action -> jamming type string
        self.act_type = (list(act_type) if act_type is not None
                         else [str(i) for i in range(self.n_actions)])
        # effectiveness matrix E[action, mode] in dB (expand per-type table to per-action)
        self.E = np.zeros((self.n_actions, self.n_modes), np.float32)
        if reactive and type_mode_db is not None:
            for ai, t in enumerate(self.act_type):
                for mi, md in enumerate(self.modes):
                    self.E[ai, mi] = type_mode_db.get(t, {}).get(md, 0.0)
        # after a type succeeds, which mode the radar switches to (by type name)
        self.mode_counter = mode_counter or {}
        self.ctx_dim = 1 + self.n_actions + 1 + self.n_modes

    # ---- context ----
    def _ctx(self, idx, prev_a, prev_r, mode):
        c = np.zeros(self.ctx_dim, np.float32)
        c[0] = self.snr_est[idx] / 20.0
        if prev_a >= 0:
            c[1 + prev_a] = 1.0
        c[1 + self.n_actions] = prev_r
        c[1 + self.n_actions + 1 + mode] = 1.0        # one-hot current radar mode
        return c

    def effective_jsr_db(self, idx, a, mode):
        return float(self.jsr[idx, a] + (self.E[a, mode] if self.reactive else 0.0))

    def reward(self, idx, a, mode):
        return (self.effective_jsr_db(idx, a, mode) - self.mu) / self.sd

    def _update_mode(self, a):
        """If the jam beat the current mode, the radar switches to the mode that
        counters the type just used; otherwise it falls back to MF."""
        if not self.reactive:
            return
        beat = self.E[a, self.cur_mode] >= -1e-6      # this type wins the current mode
        t = self.act_type[a]
        if beat and t in self.mode_counter and self.mode_counter[t] in self.modes:
            self.cur_mode = self.modes.index(self.mode_counter[t])
        else:
            self.cur_mode = 0                          # relax to MF

    # ---- gym-like API ----
    def reset(self):
        self.t, self.prev_a, self.prev_r = 0, -1, 0.0
        self.cur_mode = 0                              # radar starts in MF
        self.idx = self.rng.integers(len(self.tokens))
        return self.tokens[self.idx], self._ctx(self.idx, -1, 0.0, self.cur_mode)

    def step(self, a):
        mode = self.cur_mode
        r = float(self.reward(self.idx, a, mode))
        oracle_db = (float((self.jsr[self.idx] + self.E[:, mode]).max()) if self.reactive
                     else float(self.jsr[self.idx].max()))
        info = {"jsr_db": self.effective_jsr_db(self.idx, a, mode),
                "mode": self.modes[mode], "oracle_db": oracle_db}
        self._update_mode(a)
        self.prev_a, self.prev_r, self.t = a, r, self.t + 1
        done = self.t >= self.episode_len
        self.idx = self.rng.integers(len(self.tokens))
        return self.tokens[self.idx], self._ctx(self.idx, a, r, self.cur_mode), r, done, info

    # ---- static evaluation: every row once, radar fixed in MF ----
    def all_states(self):
        ctx = np.stack([self._ctx(i, -1, 0.0, 0) for i in range(len(self.tokens))])
        return self.tokens, ctx