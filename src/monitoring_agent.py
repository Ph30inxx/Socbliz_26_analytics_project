"""Monitoring & Learning Agent.

Runs a closed feedback loop over the held-out test period. Each episode (one
day) the agent picks a pricing policy, the environment simulates realised
demand via the estimated elasticity, and the agent scores the outcome against
live operational signals — revenue per kWh, utilisation balance, and queue/wait
pressure — then updates its policy preferences (epsilon-greedy bandit). Over
episodes the policy self-improves: the Pricing Efficiency Score trends up.

Metrics (per brief): Average Waiting Time Reduction, Customer Response Rate
(demand elasticity proxy), and Pricing Efficiency Score over time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .utils import savefig, save_csv, a

# Candidate pricing policies = (discount floor, surge ceiling) multiplier pairs,
# from conservative to aggressive. The bandit learns which serves best.
POLICIES = [
    ("conservative", 0.90, 1.15),
    ("moderate", 0.80, 1.30),
    ("aggressive", 0.70, 1.50),
    ("discount-tilt", 0.65, 1.20),
]


from .tariff_agent import price_multiplier as _multiplier


def _wait(util: np.ndarray) -> np.ndarray:
    """Queue/wait pressure proxy (M/M/1-style): rises sharply as util -> 1."""
    u = np.clip(util, 0, 0.999)
    return u / (1.0 - u)


def _simulate(day: pd.DataFrame, mn: float, mx: float, elasticity: float) -> dict:
    util0 = day["pred_utilization"].values
    ref = day["ref_price"].values
    vol0 = day["volume"].values

    mult = _multiplier(util0, mn, mx)
    dyn = ref * mult
    ratio = (mult) ** elasticity                 # dyn/ref == mult
    vol1 = vol0 * ratio
    util1 = np.clip(util0 * ratio, 0, 1)

    base_rev = (ref * vol0).sum()
    new_rev = (dyn * vol1).sum()
    eff = new_rev / max(vol1.sum(), 1e-9)        # revenue per kWh delivered

    peak = util0 > config.SURGE_UTIL
    wait_reduction = float((_wait(util0[peak]) - _wait(util1[peak])).mean()) \
        if peak.any() else 0.0
    # Customer response rate: realised %Δvolume per %Δprice across the day.
    dprice = (mult - 1.0)
    nz = np.abs(dprice) > 1e-6
    response = float(np.mean((ratio[nz] - 1.0) / dprice[nz])) if nz.any() else 0.0

    return {
        "revenue_gain_pct": 100.0 * (new_rev - base_rev) / max(base_rev, 1e-9),
        "pricing_efficiency": eff,
        "wait_reduction": wait_reduction,
        "response_rate": response,
        "mean_util_after": float(util1.mean()),
    }


def run_monitoring_agent(priced: pd.DataFrame, elasticity: float,
                         epsilon: float = 0.2, epochs: int = 8,
                         seed: int = config.RANDOM_STATE) -> dict:
    rng = np.random.default_rng(seed)
    days = sorted(priced["timestamp"].dt.date.unique())
    by_day = {d: priced[priced["timestamp"].dt.date == d] for d in days}

    # Replay the held-out days across several epochs (shuffled) so the bandit
    # has enough episodes to converge — simulating continuous operation.
    schedule = []
    for _ in range(epochs):
        order = list(days)
        rng.shuffle(order)
        schedule.extend(order)

    n_pol = len(POLICIES)
    q = np.zeros(n_pol)         # value estimate per policy
    n_pulls = np.zeros(n_pol)
    history = []

    for ep, d in enumerate(schedule):
        day = by_day[d]
        if rng.random() < epsilon or n_pulls.min() == 0:
            arm = int(rng.integers(n_pol))          # explore
        else:
            arm = int(np.argmax(q))                 # exploit
        _, mn, mx = POLICIES[arm]
        out = _simulate(day, mn, mx, elasticity)

        # Reward balances revenue with congestion relief (wait reduction),
        # penalising thin off-peak demand only weakly.
        reward = out["revenue_gain_pct"] / 100.0 + 0.5 * out["wait_reduction"]
        n_pulls[arm] += 1
        q[arm] += (reward - q[arm]) / n_pulls[arm]  # incremental mean

        history.append({
            "episode": ep + 1, "epoch": ep // len(days) + 1, "date": str(d),
            "policy": POLICIES[arm][0], "reward": reward,
            "best_policy_so_far": POLICIES[int(np.argmax(q))][0], **out})

    hist = pd.DataFrame(history)
    hist["roll_reward"] = hist["reward"].rolling(len(days), min_periods=1).mean()

    # Per-epoch means: each epoch replays the same day set, so early-vs-late
    # epochs are a fair measure of whether the feedback loop improves decisions.
    epoch_mean = hist.groupby("epoch").agg(
        reward=("reward", "mean"),
        pricing_efficiency=("pricing_efficiency", "mean"),
        revenue_gain_pct=("revenue_gain_pct", "mean")).reset_index()

    best_idx = int(np.argmax(q))
    early = float(epoch_mean["pricing_efficiency"].iloc[0])
    final = float(epoch_mean["pricing_efficiency"].iloc[-1])
    summary = {
        "best_policy": POLICIES[best_idx][0],
        "best_policy_value": float(q[best_idx]),
        "avg_wait_reduction": float(hist["wait_reduction"].mean()),
        "avg_response_rate": float(hist["response_rate"].mean()),
        "early_pricing_efficiency": early,
        "final_pricing_efficiency": final,
        "early_epoch_reward": float(epoch_mean["reward"].iloc[0]),
        "final_epoch_reward": float(epoch_mean["reward"].iloc[-1]),
        "n_episodes": int(len(hist)),
        "n_epochs": int(epoch_mean["epoch"].max()),
        "policy_pulls": {POLICIES[i][0]: int(n_pulls[i]) for i in range(n_pol)},
    }
    summary["efficiency_improvement_pct"] = 100.0 * (final / early - 1.0) \
        if early else 0.0
    print(f"  [monitor] best policy: {summary['best_policy']} | "
          f"avg wait reduction {summary['avg_wait_reduction']:.3f} | "
          f"efficiency {summary['early_pricing_efficiency']:.3f}->"
          f"{summary['final_pricing_efficiency']:.3f}")

    save_csv(hist, "monitoring_episodes")
    save_csv(pd.DataFrame([{k: v for k, v in summary.items()
                            if k != "policy_pulls"}]), "monitoring_metrics")

    # Learning curve: rolling reward over episodes + per-epoch mean reward.
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ep = a(hist["episode"])
    ax1.plot(ep, a(hist["roll_reward"]), color="#1f6f54", lw=2.5,
             label=f"Rolling reward ({len(days)}-episode)")
    ax1.scatter(ep, a(hist["reward"]), color="#bbbbbb", s=18, alpha=0.6,
                label="Per-episode reward", zorder=1)
    # Mark each epoch's mean reward at its mid-episode.
    em_x = (epoch_mean["epoch"] - 0.5) * len(days)
    ax1.plot(a(em_x), a(epoch_mean["reward"]), color="#c0392b", marker="D",
             ls=":", label="Per-epoch mean reward")
    ax1.set_xlabel("Episode"); ax1.set_ylabel("Reward (revenue + congestion relief)")
    ax1.set_title("Monitoring & Learning Agent — self-improving pricing policy "
                  f"(reward {summary['early_epoch_reward']:.3f}→"
                  f"{summary['final_epoch_reward']:.3f})")
    ax1.legend(loc="lower right")
    savefig(fig, "11_monitoring_learning_curve")
    save_csv(epoch_mean, "monitoring_epoch_means")

    return {"metrics": summary, "history": hist}
