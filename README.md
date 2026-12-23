# Latency-aware, safety-shielded RL for market making

A market maker is treated as a robot. It senses the order book, plans two quotes, and acts through a
delayed actuator, the exchange. A safety shield sits between the plan and the action, like an
emergency stop.

The project has four parts:

- **Simulator (C++20):** a limit order book with price-time priority, a latency queue, fees, and four
  market regimes: calm, volatile, toxic and out-of-distribution
- **Controllers (Python):** fixed spread, three forms of Avellaneda-Stoikov, PPO and SAC
- **Shield (C++):** keeps inventory inside a hard limit by counting every order that could still fill,
  including orders still travelling to the exchange
- **Experiments and paper:** 5 seeds, 5 latencies, 4 regimes; the draft is in `paper/`

## Results in brief

Tail loss is the average loss over the worst 5% of episodes, out of distribution, averaged over
latencies. Units are ticks times lots.

| Controller | No shield | With shield |
|---|---|---|
| Fixed spread | 14,219 | 2,194 |
| Avellaneda-Stoikov + flow signal | 720 | 670 |
| PPO | 4,998 | 1,351 |
| SAC | 1,460 | 883 |

- The shield never let inventory pass its limit of 20 lots; without it, PPO reached 234.
- A shield that ignores orders in transit broke the limit as soon as there was latency.
- PPO beat the tuned Avellaneda-Stoikov controllers in calm and volatile markets, and lost to them
  under toxic flow and out of distribution.
- On one real day (Amazon, Nasdaq, 21 June 2012), with no retraining, the learned agents lost money
  and no controller made a reliable profit. The inventory limit still held.
- Everything else is simulated.

The full paper is [paper/main.pdf](paper/main.pdf).

New to the code? Start with [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md).

## Install

You need Python 3.10 or newer, CMake 3.18 or newer, and a C++20 compiler. On Windows, install
"Desktop development with C++" from the Visual Studio Build Tools.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux or macOS
pip install -e ".[dev]"
```

## Test

```
python -m pytest                  # Python tests

cmake -S . -B build               # C++ tests
cmake --build build --config Release
ctest --test-dir build -C Release
```

## Reproduce the paper

Trained models and result files are included, so you can start at any step.

```
python -m mmrl.calibrate          # fit and tune the baselines (about 3 min)
bash scripts/train_all.sh         # train all 35 agents (about 1 h on 4 cores)
python scripts/run_experiments.py # run every experiment
python scripts/make_figures.py    # draw figures and tables
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`train_all.sh` needs a Unix shell. On Windows, use Git Bash or WSL, or train one agent at a time:

```
python -m mmrl.train ppo_shield 0
```

The real-data test needs a free sample from [LOBSTER](https://lobsterdata.com), which is not included
here. Download the level-5 Amazon files, then run:

```
python scripts/run_replay.py --data path/to/folder
```

## Try it

```python
from mmrl.controllers import FixedSpread
from mmrl.evaluate import run_episodes, summarise
from mmrl.presets import make_config

config = make_config("toxic", latency=5, shield="inflight")
print(summarise(run_episodes(FixedSpread(2.0), config, seed=0, episodes=100)))
```
