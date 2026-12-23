"""Runs a controller over many seeded episodes and summarises risk and return."""

import numpy as np

from ._core import VecSimulator

EPISODES = 1000
TEST_SEED = 1_000_000  # cannot coincide with training (0-4) or tuning (500,000) seeds
STATS = ("pnl", "objective", "max_drawdown", "mean_abs_inventory", "max_abs_inventory", "violation_rate",
         "maker_lots", "taker_lots", "fees", "spread_capture", "markout", "toxic_share",
         "emergencies")


def run_episodes(controller, config, seed, episodes=EPISODES):
    """Returns {stat: array of length `episodes`}. Same seed, same market for every controller."""
    return run_batch(controller, VecSimulator([config], episodes, seed, auto_reset=False),
                     config.horizon)


def run_batch(controller, sim, horizon):
    """Steps a batch of episodes to the end and collects their statistics."""
    obs = sim.observe()
    for _ in range(horizon):
        obs, _, dones, _ = sim.step(controller(obs))
    assert dones.all()
    rows = [sim.last_stats(i) for i in range(len(sim))]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in STATS}


def cvar_loss(pnl, level=0.95):
    """Average loss over the worst 5% of episodes (last axis). Positive means money lost."""
    pnl = np.asarray(pnl)
    worst = max(1, round(pnl.shape[-1] * (1 - level)))
    return -np.partition(pnl, worst - 1, axis=-1)[..., :worst].mean(axis=-1)


def paired_bootstrap(a, b, statistic, draws=1000, seed=0):
    """95% interval for statistic(a) - statistic(b), averaged over training seeds.

    a, b: P&L arrays of shape (training seeds, ..., episodes) on the same test episodes.
    `statistic` maps one seed's array to a number.
    Both sources of luck are resampled: which seeds were trained (independently for a
    and b) and which episodes were drawn (jointly, because the episodes are shared).
    """
    rng = np.random.default_rng(seed)
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    point = np.mean([statistic(x) for x in a]) - np.mean([statistic(x) for x in b])
    diffs = []
    for _ in range(draws):
        episodes = rng.integers(a.shape[-1], size=a.shape[-1])
        sample = [np.mean([statistic(m[i][..., episodes])
                           for i in rng.integers(len(m), size=len(m))]) for m in (a, b)]
        diffs.append(sample[0] - sample[1])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(low), float(high)


def summarise(stats):
    pnl = stats["pnl"]
    out = {k: float(v.mean()) for k, v in stats.items()}
    out["pnl_std"] = float(pnl.std(ddof=1))
    out["sharpe"] = float(pnl.mean() / pnl.std(ddof=1)) if pnl.std() > 0 else 0.0  # per episode, not annualised
    out["cvar95"] = float(cvar_loss(pnl))
    out["worst_inventory"] = float(stats["max_abs_inventory"].max())
    return out
