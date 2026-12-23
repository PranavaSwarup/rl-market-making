"""Runs a controller over many seeded episodes and summarises risk and return."""

import numpy as np

from ._core import VecSimulator

EPISODES = 400
STATS = ("pnl", "objective", "max_drawdown", "mean_abs_inventory", "max_abs_inventory", "violation_rate",
         "maker_lots", "taker_lots", "fees", "spread_capture", "markout", "toxic_share",
         "emergencies")


def eval_seed(seed):
    """Test episodes. Offset so they can never coincide with training or tuning seeds."""
    return 1_000_000 + seed


def run_episodes(controller, config, seed, episodes=EPISODES):
    """Returns {stat: array of length `episodes`}. Same seed, same market for every controller."""
    sim = VecSimulator([config], episodes, seed, auto_reset=False)
    obs = sim.observe()
    for _ in range(config.horizon):
        obs, _, dones, _ = sim.step(controller(obs))
    assert dones.all()
    rows = [sim.last_stats(i) for i in range(episodes)]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in STATS}


def cvar_loss(pnl, level=0.95):
    """Average loss over the worst 5% of episodes. Positive means money lost."""
    losses = np.sort(-np.asarray(pnl))[::-1]
    return float(losses[:max(1, round(len(losses) * (1 - level)))].mean())


def summarise(stats):
    pnl = stats["pnl"]
    out = {k: float(v.mean()) for k, v in stats.items()}
    out["pnl_std"] = float(pnl.std(ddof=1))
    out["sharpe"] = float(pnl.mean() / pnl.std(ddof=1))  # per episode, not annualised
    out["cvar95"] = cvar_loss(pnl)
    out["worst_inventory"] = float(stats["max_abs_inventory"].max())
    return out
