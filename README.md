# Latency-aware, safety-shielded RL for market making

A market maker is treated as a robot. It senses the order book, plans two quotes, and acts through a
delayed actuator, the exchange. A safety shield sits between the plan and the action, like an
emergency stop.

The project has four parts:

- **Simulator (C++20):** a limit order book with price-time priority, a latency queue, fees, and four
  market regimes: calm, volatile, toxic and out-of-distribution
- **Controllers (Python):** fixed spread, Avellaneda-Stoikov, PPO and SAC
- **Shield (C++):** keeps inventory inside a hard limit by counting every order that could still fill,
  including orders still travelling to the exchange
- **Experiments and paper:** 5 seeds, 5 latencies, 4 regimes; the draft is in `paper/`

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

## Try it

```python
from mmrl.controllers import FixedSpread
from mmrl.evaluate import run_episodes, summarise
from mmrl.presets import make_config

config = make_config("toxic", latency=5, shield="inflight")
print(summarise(run_episodes(FixedSpread(2.0), config, seed=0, episodes=100)))
```
