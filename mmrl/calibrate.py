"""Fits the Avellaneda-Stoikov inputs and tunes both baselines.

The baselines get the same help as the learned agents: parameters are chosen on
the same training markets, using episodes that are never used for testing.
Avellaneda-Stoikov is tuned for the agents' own objective. The fixed spread is tuned
for plain P&L: it has no inventory control, so under the inventory-penalised
objective its best setting is not to trade at all.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ._core import Simulator
from .controllers import AvellanedaStoikov, FixedSpread
from .evaluate import run_episodes
from .presets import NSE_COSTS, make_config, training_configs

VALIDATION_SEED = 500_000
EPISODES = 200  # per training market and candidate; 15 markets, so 3,000 episodes each
GAMMAS = (0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5)
SKEWS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)  # stationary model: ticks of skew per lot held
FLOW_SKEWS = (0.0, 1.0, 2.0, 4.0, 8.0)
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


def build(params, market):
    """Turns a parameter dict from calibration.json into a controller."""
    if "offset" in params:
        return FixedSpread(params["offset"])
    params = dict(params)
    skew = params.pop("skew", None)
    if skew is not None:
        params["horizon_left"] = skew / (params["gamma"] * market["sigma"] ** 2)
    return AvellanedaStoikov(sigma=market["sigma"], k=market["k"], **params)


def score(job):
    """Mean of `metric` over every (regime, latency) training market."""
    params, market, shield, metric, costs = job
    controller = build(params, market)
    return float(np.mean([
        run_episodes(controller, c, VALIDATION_SEED, EPISODES)[metric].mean()
        for c in training_configs(shield, **costs)]))


def best(pool, candidates, market, shield, metric, costs):
    scores = list(pool.map(score, [(p, market, shield, metric, costs) for p in candidates]))
    winner = candidates[int(np.argmax(scores))]
    return winner, [dict(params=p, score=s) for p, s in zip(candidates, scores)]


def tune(pool, market, shield, costs):
    # The formulas ignore fees. With large ones, widen each side by the average cost.
    markup = dict(markup=costs["maker_fee"] + costs["sell_tax"] / 2) if costs else {}
    extra = markup.get("markup", 0.0)
    args = (market, shield)

    fixed, log_fixed = best(pool, [dict(offset=o + extra) for o in OFFSETS if o + extra <= 8.0],
                            *args, "pnl", costs)
    textbook, log_textbook = best(pool, [dict(gamma=g, **markup) for g in GAMMAS],
                                  *args, "objective", costs)
    stationary, log_stationary = best(
        pool, [dict(gamma=g, skew=c, **markup) for g in (0.01, 0.1, 0.5) for c in SKEWS],
        *args, "objective", costs)
    flow, log_flow = best(
        pool, [dict(gamma=stationary["gamma"], skew=c, flow_skew=f, **markup)
               for c in SKEWS for f in FLOW_SKEWS],
        *args, "objective", costs)
    return dict(fixed=fixed, as_textbook=textbook, as_stationary=stationary, as_flow=flow,
                scores=log_fixed + log_textbook + log_stationary + log_flow)


def main():
    market = fit_market()
    out = dict(market=market)
    with ProcessPoolExecutor() as pool:
        for name, shield, costs in (("none", "none", {}), ("inflight", "inflight", {}),
                                    ("nse", "inflight", NSE_COSTS)):
            out[name] = tune(pool, market, shield, costs)
            print(name, {k: v for k, v in out[name].items() if k != "scores"}, flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/calibration.json").write_text(json.dumps(out, indent=1))


def load_baselines(setting="none", path="results/calibration.json"):
    data = json.loads(Path(path).read_text())
    return {name: build(data[setting][name], data["market"])
            for name in ("fixed", "as_textbook", "as_stationary", "as_flow")}


if __name__ == "__main__":
    main()
