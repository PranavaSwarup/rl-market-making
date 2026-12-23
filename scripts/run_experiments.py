"""Runs every experiment in the paper on held-out episodes and writes tidy CSV files.

    python scripts/run_experiments.py            # everything
    python scripts/run_experiments.py grid       # one experiment
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

from mmrl.calibrate import GAMMAS, load_baselines  # noqa: E402
from mmrl.controllers import AvellanedaStoikov  # noqa: E402
from mmrl.evaluate import eval_seed, run_episodes, summarise  # noqa: E402
from mmrl.presets import LATENCIES, NSE_COSTS, REGIMES, SEEDS, make_config  # noqa: E402
from mmrl.train import VARIANTS, load  # noqa: E402

# label: (controller, shield while testing)
MAIN = {
    "Fixed": ("fixed", "none"),
    "AS": ("as", "none"),
    "AS+shield": ("as", "inflight"),
    "PPO": ("ppo", "none"),
    "PPO+shield": ("ppo_shield", "inflight"),
    "SAC": ("sac", "none"),
    "SAC+shield": ("sac_shield", "inflight"),
}


@lru_cache(maxsize=None)
def controller(name, shield, seed, nse=False):
    if name.startswith("as@"):
        base = load_baselines()["as"]
        return AvellanedaStoikov(float(name[3:]), base.sigma, base.k)
    if name in VARIANTS:
        return load(name, seed)
    return load_baselines("nse" if nse else "inflight" if shield == "inflight" else "none")[name]


def run(job):
    torch.set_num_threads(1)
    label, name, shield, regime, latency, seed, overrides = job
    config = make_config(regime, latency, shield, **overrides)
    policy = controller(name, shield, seed, nse=overrides == NSE_COSTS)
    row = summarise(run_episodes(policy, config, eval_seed(seed)))
    return dict(label=label, controller=name, shield=shield, regime=regime, latency=latency,
                seed=seed, **{f"cfg_{k}": v for k, v in overrides.items()}, **row)


def grid():
    """Main result: 7 controllers x 4 regimes x 5 latencies x 5 seeds."""
    return [(label, *spec, r, tau, s, {}) for label, spec in MAIN.items()
            for r in REGIMES for tau in LATENCIES for s in SEEDS]


def shield_ablation():
    """The same unshielded-trained policy behind no shield, a naive one, and ours."""
    return [(f"PPO/{sh}", "ppo", sh, r, tau, s, {}) for sh in ("none", "position", "inflight")
            for r in ("toxic", "ood") for tau in LATENCIES for s in SEEDS]


def policy_ablation():
    """What seeing the delay is worth, and what training on varied markets is worth."""
    return [(name, name, "none", r, tau, s, {}) for name in ("ppo", "ppo_blind", "ppo_nominal")
            for r in REGIMES for tau in LATENCIES for s in SEEDS]


def frontier():
    """Avellaneda-Stoikov at every risk aversion, so one lucky gamma cannot decide the result."""
    return [(f"AS g={g}", f"as@{g}", sh, r, tau, s, {}) for g in GAMMAS
            for sh in ("none", "inflight") for r in ("calm", "toxic", "ood") for tau in (0, 5)
            for s in SEEDS]


def nse():
    """Indian equity costs: agents tuned for the default fees versus agents tuned for NSE costs."""
    jobs = []
    for label, name in (("PPO (default fees)", "ppo_shield"), ("PPO (retrained)", "ppo_nse"),
                        ("AS (cost markup)", "as"), ("Fixed (cost markup)", "fixed")):
        jobs += [(label, name, "inflight", r, tau, s, NSE_COSTS)
                 for r in ("calm", "volatile", "toxic") for tau in (0, 5) for s in SEEDS]
    return jobs


EXPERIMENTS = dict(grid=grid, shield_ablation=shield_ablation, policy_ablation=policy_ablation,
                   frontier=frontier, nse=nse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.names:
            rows = list(pool.map(run, EXPERIMENTS[name](), chunksize=4))
            with open(f"results/{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"{name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
