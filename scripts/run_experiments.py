"""Runs every experiment in the paper on held-out episodes and writes tidy CSV files.

    python scripts/run_experiments.py            # everything
    python scripts/run_experiments.py grid       # one experiment
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mmrl.calibrate import GAMMAS, SKEWS, build, load_baselines  # noqa: E402
from mmrl.evaluate import TEST_SEED, run_episodes, summarise  # noqa: E402
from mmrl.presets import LATENCIES, NSE_COSTS, REGIMES, SEEDS, make_config  # noqa: E402
from mmrl.train import VARIANTS, load  # noqa: E402

# label: (controller, shield while testing)
MAIN = {
    "Fixed": ("fixed", "none"),
    "Fixed+shield": ("fixed", "inflight"),
    "AS": ("as_textbook", "none"),
    "AS+shield": ("as_textbook", "inflight"),
    "AS-stat": ("as_stationary", "none"),
    "AS-stat+shield": ("as_stationary", "inflight"),
    "AS-flow": ("as_flow", "none"),
    "AS-flow+shield": ("as_flow", "inflight"),
    "PPO": ("ppo", "none"),
    "PPO+shield": ("ppo_shield", "inflight"),
    "SAC": ("sac", "none"),
    "SAC+shield": ("sac_shield", "inflight"),
}
# Leaves only the hard inventory check: no soft zone and no emergency stop.
HARD_CHECK_ONLY = dict(soft_fraction=2.0, drawdown_limit=1e9)


def seeds(name):
    """Learned agents have five training seeds; the formulas have nothing random in them."""
    return SEEDS if name in VARIANTS else (0,)


@lru_cache(maxsize=None)
def controller(name, setting, seed):
    if name in VARIANTS:
        return load(name, seed)
    if ":" in name:  # frontier points, for example "gamma:0.1" or "skew:2.0"
        market = json.loads(Path("results/calibration.json").read_text())["market"]
        kind, value = name.split(":")
        params = dict(gamma=float(value)) if kind == "gamma" else dict(gamma=0.1, skew=float(value))
        return build(params, market)
    return load_baselines(setting)[name]


def run(job):
    """One controller in one market. Every job uses the same 1,000 test episodes."""
    torch.set_num_threads(1)
    label, name, shield, regime, latency, seed, overrides = job
    setting = "nse" if overrides == NSE_COSTS else "inflight" if shield == "inflight" else "none"
    stats = run_episodes(controller(name, setting, seed),
                         make_config(regime, latency, shield, **overrides), TEST_SEED)
    row = dict(label=label, controller=name, shield=shield, regime=regime, latency=latency,
               seed=seed, **summarise(stats))
    return row, stats["pnl"].astype(np.float32)


def cross(specs, regimes=tuple(REGIMES), latencies=LATENCIES, overrides=None):
    return [(label, name, shield, r, tau, s, overrides or {}) for label, (name, shield) in
            specs.items() for r in regimes for tau in latencies for s in seeds(name)]


def grid():
    """Main result: 12 controllers x 4 regimes x 5 latencies."""
    return cross(MAIN)


def shield_ablation():
    """The same policy, trained without a shield, behind no check, a naive one, and ours."""
    jobs = []
    for sh in ("none", "position", "inflight"):
        jobs += cross({f"{sh}/full": ("ppo", sh)}, ("toxic", "ood"))
        if sh != "none":
            jobs += cross({f"{sh}/hard": ("ppo", sh)}, ("toxic", "ood"), overrides=HARD_CHECK_ONLY)
    return jobs


def policy_ablation():
    """What seeing the delay is worth, and what training on varied markets is worth."""
    return cross({n: (n, "none") for n in ("ppo", "ppo_blind", "ppo_nominal")})


def frontier():
    """Both analytical models at every setting, so one unlucky choice cannot decide the result."""
    specs = {f"gamma:{g}": (f"gamma:{g}", "none") for g in GAMMAS}
    specs |= {f"skew:{c}": (f"skew:{c}", "none") for c in SKEWS}
    return cross(specs, ("calm", "toxic", "ood"), (0, 5))


def no_depth_hint():
    """Toxic bursts in which background makers do not thin the book in advance."""
    names = ("AS-stat", "AS-flow", "PPO", "PPO+shield", "SAC", "SAC+shield")
    return cross({n: MAIN[n] for n in names}, ("toxic",), (0, 5), dict(burst_depth_mult=1.0))


def nse():
    """Indian equity costs: tuned for the default fees versus tuned for NSE costs."""
    return cross({
        "PPO, default fees": ("ppo_shield", "inflight"),
        "PPO, retrained": ("ppo_nse", "inflight"),
        "AS-flow, retuned": ("as_flow", "inflight"),
        "Fixed, retuned": ("fixed", "inflight"),
    }, ("calm", "volatile", "toxic"), (0, 5), NSE_COSTS)


EXPERIMENTS = dict(grid=grid, shield_ablation=shield_ablation, policy_ablation=policy_ablation,
                   frontier=frontier, no_depth_hint=no_depth_hint, nse=nse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.names:
            rows, pnl = zip(*pool.map(run, EXPERIMENTS[name](), chunksize=2))
            with open(f"results/{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            if name == "grid":  # per-episode P&L, row by row, for the paired bootstrap
                np.savez_compressed("results/grid_pnl.npz", pnl=np.stack(pnl))
            print(f"{name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
