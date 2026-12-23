"""Fits the Avellaneda-Stoikov inputs and tunes both baselines.

The baselines get the same help as the learned agents: parameters are chosen on
the same training markets, using episodes that are never used for testing.
Avellaneda-Stoikov is tuned for the agents' own objective. The fixed spread is tuned
for plain P&L: it has no inventory control, so under the inventory-penalised
objective its best setting is not to trade at all.
"""

import json
from pathlib import Path

import numpy as np

from ._core import Simulator
from .controllers import AvellanedaStoikov, FixedSpread
from .evaluate import run_episodes
from .presets import NSE_COSTS, make_config, training_configs

VALIDATION_SEED = 500_000
GAMMAS = (0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5)
OFFSETS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)


def fit_market(episodes=60):
    """sigma from mid changes; A and k from fill rates lambda(d) = A exp(-k d), calm market."""
    config = make_config("calm")
    moves = []
    for i in range(episodes):
        sim = Simulator(config, VALIDATION_SEED + i)
        start = sim.mid
        for _ in range(config.horizon - 1):
            sim.step(99, 99)
        moves.append(sim.mid - start)
    # Whole-episode moves: tick rounding inflates the variance of one-step moves.
    sigma = float(np.std(moves) / np.sqrt(config.horizon - 1))

    distance, rate = [], []
    for offset in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        stats = run_episodes(FixedSpread(offset), config, VALIDATION_SEED, episodes)
        distance.append(stats["spread_capture"].mean())  # distance after tick rounding
        rate.append(stats["maker_lots"].mean() / (2 * config.horizon))
    slope, intercept = np.polyfit(distance, np.log(rate), 1)
    return dict(sigma=sigma, k=float(-slope), A=float(np.exp(intercept)),
                fit_distance=distance, fit_rate=rate)


def score(controller, shield, metric, **overrides):
    """Mean of `metric` over every (regime, latency) training market."""
    return float(np.mean([run_episodes(controller, c, VALIDATION_SEED, 60)[metric].mean()
                          for c in training_configs(shield, **overrides)]))


def main():
    market = fit_market()
    out = dict(market=market)
    for name, shield, costs in (("none", "none", {}), ("inflight", "inflight", {}),
                                ("nse", "inflight", NSE_COSTS)):
        # With NSE costs, plain formulas ignore fees, so quotes are widened by the average cost.
        markup = costs["maker_fee"] + costs["sell_tax"] / 2 if costs else 0.0
        fixed = {o: score(FixedSpread(o + markup), shield, "pnl", **costs)
                 for o in OFFSETS if o + markup <= 8.0}  # wider than 8 ticks is not quoting
        stoikov = {g: score(AvellanedaStoikov(g, market["sigma"], market["k"], markup=markup),
                            shield, "objective", **costs) for g in GAMMAS}
        out[name] = dict(offset=max(fixed, key=fixed.get), gamma=max(stoikov, key=stoikov.get),
                         markup=markup, fixed_scores=fixed, gamma_scores=stoikov)
    Path("results").mkdir(exist_ok=True)
    Path("results/calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def load_baselines(setting="none", path="results/calibration.json"):
    data = json.loads(Path(path).read_text())
    market, chosen = data["market"], data[setting]
    return {
        "fixed": FixedSpread(chosen["offset"] + chosen["markup"]),
        "as": AvellanedaStoikov(chosen["gamma"], market["sigma"], market["k"],
                                markup=chosen["markup"]),
    }


if __name__ == "__main__":
    main()
