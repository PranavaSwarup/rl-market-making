"""Zero-shot test on real data: agents trained in simulation, replayed on one Nasdaq day.

    python scripts/run_replay.py --data path/to/lobster --ticker AMZN
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402
from run_experiments import MAIN, controller, seeds  # noqa: E402

from mmrl import VecSimulator  # noqa: E402
from mmrl.evaluate import run_batch  # noqa: E402
from mmrl.presets import LATENCIES, make_config  # noqa: E402
from mmrl.replay import build_tape, read_lobster, window_starts  # noqa: E402

KEEP = ("pnl", "max_drawdown", "mean_abs_inventory", "max_abs_inventory", "violation_rate",
        "maker_lots", "spread_capture", "markout", "emergencies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--ticker", nargs="+", default=["AMZN"])
    args = parser.parse_args()
    frames = []
    for ticker in args.ticker:
        tape, units = build_tape(*read_lobster(args.data, ticker))
        starts = window_starts(tape)
        print(ticker, units, f"{len(starts)} windows of 1,000 seconds", flush=True)
        for label, (name, shield) in MAIN.items():
            setting = "inflight" if shield == "inflight" else "none"
            for latency in LATENCIES:
                for seed in seeds(name):
                    config = make_config("calm", latency, shield)
                    stats = run_batch(controller(name, setting, seed),
                                      VecSimulator(config, tape, starts), config.horizon)
                    frames.append(pd.DataFrame({k: stats[k] for k in KEEP}).assign(
                        ticker=ticker, label=label, latency=latency, seed=seed,
                        window=range(len(starts))))
    pd.concat(frames).to_csv("results/replay.csv", index=False)


if __name__ == "__main__":
    main()
