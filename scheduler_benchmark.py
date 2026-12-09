"""Train and compare DQN agents on a synthetic compute-scheduling benchmark."""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

FEATURES = ["queue", "incoming jobs", "job complexity", "energy price", "previous profile", "time"]
MODELS = ["DQN", "Dueling DQN", "Attention Dueling DQN"]
HORIZON = 32
CAPACITY = np.array([3, 6, 10])
POWER = np.array([1.0, 2.5, 5.0])


class Scheduler:
    def __init__(self, scenario):
        self.scenario = scenario
        self.time = self.queue = self.previous = 0
        self.queue_total = self.dropped_total = self.energy_total = 0

    def state(self):
        return np.array([self.queue, *self.scenario[self.time], self.previous,
                         self.time / HORIZON], dtype=np.float32)

    def step(self, action):
        incoming, complexity, price = self.scenario[self.time]
        backlog = self.queue + incoming
        served = min(backlog, int(CAPACITY[action] / complexity))
        backlog -= served
        dropped = max(0, backlog - 24)
        self.queue = min(backlog, 24)
        self.queue_total += self.queue
        self.dropped_total += dropped
        self.energy_total += POWER[action]
        reward = (served - 0.5 * self.queue - 2 * dropped
                  - 0.75 * POWER[action] * price - 0.15 * abs(action - self.previous))
        self.previous = action
        self.time += 1
        done = self.time == HORIZON
        if done:
            reward -= self.queue
        return self.state(), float(reward), done


def scenarios():
    rng = np.random.default_rng(2026)
    rate = rng.uniform(1.5, 6.5, (400, 1))
    wave = np.sin(np.linspace(0, 4 * np.pi, HORIZON + 1) + rng.uniform(0, 6.28, (400, 1)))
    arrivals = rng.poisson(rate * (1 + 0.45 * wave))
    complexity = rng.uniform(0.8, 1.8, arrivals.shape)
    price = rng.uniform(0.6, 1.6, arrivals.shape)
    data = np.stack([arrivals, complexity, price], axis=-1)
    ids = rng.permutation(len(data))
    return data, dict(zip(["train", "validation", "test"], np.split(ids, [280, 340])))


def fit_normalization(train):
    rng = np.random.default_rng(17)
    states = []
    for scenario in train:
        env = Scheduler(scenario)
        for _ in range(HORIZON):
            states.append(env.state())
            env.step(rng.integers(3))
    states = np.stack(states)
    return states.mean(0), states.std(0).clip(min=1e-6)


class Network(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.dueling = name != "DQN"
        self.attention = None
        if name == MODELS[2]:
            self.feature_ids = nn.Parameter(torch.randn(len(FEATURES), 16) * 0.1)
            self.embed = nn.Linear(1, 16)
            self.attention = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))
            self.context = nn.Linear(len(FEATURES), len(FEATURES))
        self.encoder = nn.Sequential(nn.Linear(len(FEATURES), 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU())
        self.advantage = nn.Linear(64, 3)
        if self.dueling:
            self.value = nn.Linear(64, 1)

    def weights(self, x):
        tokens = self.embed(x.unsqueeze(-1)) + self.feature_ids
        logits = self.attention(tokens).squeeze(-1) + self.context(x)
        return logits.softmax(dim=-1)

    def forward(self, x):
        if self.attention is not None:
            x = x * self.weights(x) * len(FEATURES)
        hidden = self.encoder(x)
        advantage = self.advantage(hidden)
        if self.dueling:
            return self.value(hidden) + advantage - advantage.mean(dim=-1, keepdim=True)
        return advantage


def rule_action(state):
    queue, incoming, complexity, price, previous, _ = state
    served = np.minimum(queue + incoming, np.floor(CAPACITY / complexity))
    backlog = queue + incoming - served
    dropped = np.maximum(backlog - 24, 0)
    score = (served - 0.5 * np.minimum(backlog, 24) - 2 * dropped
             - 0.75 * POWER * price - 0.15 * np.abs(np.arange(3) - previous))
    return int(np.argmax(score))


@torch.no_grad()
def evaluate(model, split, normalize, seed, *, use_rule=False):
    rng = np.random.default_rng(seed)
    returns, weights, outcomes = [], [], []
    for scenario in split:
        env = Scheduler(scenario)
        total = 0
        for _ in range(HORIZON):
            if use_rule:
                action = rule_action(env.state())
            elif model is None:
                action = int(rng.integers(3))
            else:
                state = torch.from_numpy(normalize(env.state()))
                action = int(model(state).argmax())
                if model.attention is not None:
                    weights.append(model.weights(state).numpy())
            _, reward, _ = env.step(action)
            total += reward
        returns.append(total)
        outcomes.append([env.queue_total / HORIZON, env.dropped_total, env.energy_total])
    return returns, np.mean(weights, axis=0).tolist() if weights else None, outcomes


def train(name, split, validation, normalize, seed, episodes, out):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Network(name)
    target = Network(name)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    replay = deque(maxlen=12000)
    history, best_state = [], None
    best_score, updates = -np.inf, 0
    for episode in range(1, episodes + 1):
        env = Scheduler(split[rng.integers(len(split))])
        epsilon = max(0.05, 1 - (episode - 1) / max(1, episodes * 0.7))
        state = normalize(env.state())
        total, losses = 0, []
        for step in range(HORIZON):
            if rng.random() < epsilon:
                action = int(rng.integers(3))
            else:
                with torch.no_grad():
                    action = int(model(torch.from_numpy(state)).argmax())
            next_state, reward, done = env.step(action)
            next_state = normalize(next_state)
            replay.append((state, action, reward, next_state, done))
            state = next_state
            total += reward
            if len(replay) < 256 or step % 4:
                continue
            rows = [replay[i] for i in rng.choice(len(replay), 64, replace=False)]
            states, actions, rewards, next_states, terminals = map(np.asarray, zip(*rows))
            q = model(torch.from_numpy(states)).gather(1, torch.tensor(actions)[:, None]).squeeze(1)
            with torch.no_grad():
                next_q = target(torch.from_numpy(next_states)).max(1).values
                expected = torch.tensor(rewards, dtype=torch.float32) + 0.98 * next_q * torch.tensor(~terminals)
            loss = nn.functional.smooth_l1_loss(q, expected)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            losses.append(float(loss.detach()))
            updates += 1
            if updates % 100 == 0:
                target.load_state_dict(model.state_dict())
        row = {"episode": episode, "reward": total, "loss": np.mean(losses) if losses else None,
               "validation": None}
        if episode % 20 == 0 or episode in (1, episodes):
            row["validation"] = score = float(np.mean(evaluate(model, validation, normalize, seed)[0]))
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append(row)
    model.load_state_dict(best_state)
    torch.save(best_state, out / f"{name.lower().replace(' ', '_')}_{seed}.pt")
    return model, history


def plots(histories, results, weights, out):
    for key, label in [("reward", "Training episode return"), ("loss", "Training Huber loss"),
                       ("validation", "Validation mean return")]:
        fig, ax = plt.subplots()
        for name, runs in histories.items():
            episodes = [row["episode"] for row in runs[0] if row[key] is not None]
            values = np.array([[row[key] for row in run if row[key] is not None] for run in runs])
            if key == "reward":
                window = min(15, len(episodes))
                values = np.stack([np.convolve(run, np.ones(window) / window, "valid") for run in values])
                episodes = episodes[window - 1:]
            mean, std = values.mean(0), values.std(0)
            ax.plot(episodes, mean, label=name)
            ax.fill_between(episodes, mean - std, mean + std, alpha=0.15)
        ax.set(xlabel="Episode", ylabel=label)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{key}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    names = list(results)
    means = np.array([[np.mean(run) for run in results[name]] for name in names])
    ax.bar(names, means.mean(1), yerr=means.std(1), capsize=4)
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylabel("Held-out mean return")
    fig.tight_layout()
    fig.savefig(out / "test_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.barh(FEATURES, np.mean(weights, axis=0), xerr=np.std(weights, axis=0))
    ax.set_xlabel("Mean attention weight on held-out states")
    fig.tight_layout()
    fig.savefig(out / "attention.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--train-scenarios", type=int, default=280)
    parser.add_argument("--out", type=Path, default=Path("scheduler_results"))
    args = parser.parse_args()
    if args.episodes < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least one episode and distinct seeds.")
    if not 1 <= args.train_scenarios <= 280:
        parser.error("--train-scenarios must be between 1 and 280.")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    data, ids = scenarios()
    split = {name: data[index] for name, index in ids.items()}
    assert np.isfinite(data).all()
    assert len(set(np.concatenate(list(ids.values())))) == len(data)
    selected_ids = ids["train"][:args.train_scenarios]
    selected_train = data[selected_ids]
    mean, std = fit_normalization(selected_train)

    def normalize(state):
        return (state - mean) / std

    np.savez_compressed(args.out / "scenarios.npz", scenarios=data, **ids,
                        selected_train=selected_ids, mean=mean, std=std)
    results = {name: [] for name in ["Random", "Rule-based", *MODELS]}
    outcomes = {name: [] for name in results}
    weights, histories = [], {name: [] for name in MODELS}
    for seed in args.seeds:
        for baseline in ("Random", "Rule-based"):
            returns, _, measures = evaluate(None, split["test"], normalize, seed,
                                            use_rule=baseline == "Rule-based")
            results[baseline].append(returns)
            outcomes[baseline].append(measures)
        for name in MODELS:
            model, history = train(name, selected_train, split["validation"], normalize,
                                   seed, args.episodes, args.out)
            histories[name].append(history)
            returns, attention, measures = evaluate(model, split["test"], normalize, seed)
            results[name].append(returns)
            outcomes[name].append(measures)
            if attention is not None:
                weights.append(attention)
            print(f"{name}, seed {seed}, test return {np.mean(returns):.2f}", flush=True)
    summary = {}
    for name, runs in results.items():
        means = np.mean(runs, axis=1)
        summary[name] = {"mean": float(means.mean()), "seed_sd": float(means.std()),
                         "seed_means": means.tolist()}
        summary[name].update(zip(["mean_queue", "dropped_jobs_per_episode",
                                  "energy_per_episode"], np.mean(outcomes[name], axis=(0, 1)).tolist()))
    paired = np.asarray(results[MODELS[2]]) - np.asarray(results[MODELS[1]])
    bootstrap_rng = np.random.default_rng(9)
    seed_samples = bootstrap_rng.integers(len(args.seeds), size=(5000, len(args.seeds), 1))
    scenario_samples = bootstrap_rng.integers(len(ids["test"]), size=(5000, 1, len(ids["test"])))
    interval = np.quantile(paired[seed_samples, scenario_samples].mean(axis=(1, 2)), [0.025, 0.975])
    metadata = {"data_shape": list(data.shape), "missing_values": int(np.isnan(data).sum()),
                "scenario_features": FEATURES[1:4], "state_features": FEATURES,
                "split_counts": {name: len(index) for name, index in ids.items()},
                "selected_training_scenarios": len(selected_ids),
                "selected_training_ids": selected_ids.tolist(),
                "episodes": args.episodes, "seeds": args.seeds, "learning_rate": 0.001,
                "batch_size": 64, "discount": 0.98, "target_update_interval": 100,
                "attention_minus_dueling": {"mean": float(paired.mean()),
                                            "bootstrap_95_percent_interval": interval.tolist()},
                "summary": summary, "test_returns": results, "attention_per_seed": weights}
    (args.out / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (args.out / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "seed", "episode", "reward", "loss", "validation"])
        writer.writeheader()
        for name, runs in histories.items():
            for seed, run in zip(args.seeds, runs):
                writer.writerows(dict(row, model=name, seed=seed) for row in run)
    plots(histories, results, weights, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

