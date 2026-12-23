# Code guide

Read the code in this order. Each row builds on the one before it.

| # | File | What it does | Be able to explain |
|---|---|---|---|
| 1 | `cpp/include/mm/order_book.hpp`, `cpp/src/order_book.cpp` | The matching engine | Why a map, a list and a hash map together give price-time priority and O(1) cancels |
| 2 | `cpp/tests/test_order_book.cpp` | Small worked examples | `MarketOrderWalksTheBook`, by hand |
| 3 | `cpp/include/mm/config.hpp` | Every parameter, with units | What each group of numbers controls |
| 4 | `cpp/src/market.cpp` | Hidden price, background makers, noise and informed traders | How a toxic burst hurts a slow quote |
| 5 | `cpp/src/simulator.cpp` | One episode: messages, latency, accounts, reward | The five events inside `step`, in order |
| 6 | `cpp/include/mm/shield.hpp` | The safety shield | The proof in the header comment |
| 7 | `mmrl/envs.py` | Gymnasium wrapper | What the 2 actions and 20 observations mean |
| 8 | `mmrl/controllers.py` | Fixed spread and three forms of Avellaneda-Stoikov | What gamma does to the quotes, and why the stationary form does better |
| 9 | `mmrl/train.py` | PPO and SAC training | The seven variants and what each one tests |
| 10 | `mmrl/evaluate.py`, `scripts/run_experiments.py` | Held-out testing | Why every controller sees the same markets |
| 11 | `mmrl/replay.py`, `scripts/run_replay.py` | The test on a real trading day | How real prices and sizes are rescaled, and why no step can see the future |

## One step of the simulator

```
 observe state at end of step t-1
        |
        v
 policy -> (half-spread, skew) -> bid / ask offsets
        |
        v
 SHIELD: worst case inside [-q_max, q_max]?  drawdown too large?
        |
        v
 message queue (waits `latency` steps)
        |
        v
 exchange: cancel old quote, place new one
        |
        v
 hidden price moves -> background makers requote -> market orders arrive
        |                (may hit our stale quote)     (may fill our quote)
        v
 cash, inventory, reward = change in wealth - eta * q^2
```

## Observation vector

| Index | Feature | Group |
|---|---|---|
| 0-5 | spread, depth imbalance, volatility, fast and slow signed flow, recent return | market |
| 6-9 | inventory / q_max, time left, drawdown, in cooldown | own state |
| 10-13 | distance of resting bid and ask, and whether each exists | own quotes |
| 14-19 | latency, buys and sells in flight, latest bid and ask in flight, messages in flight | delay |

## Design choices worth defending

| Choice | Reason |
|---|---|
| The mid ignores the agent's own quotes | Otherwise the agent could move the price its inventory is valued at |
| Background cancels remove the newest orders first | The agent moves up the queue as little as possible, so fills are not overstated |
| Hand-written random distributions | The standard library's differ between compilers, which would break reproducibility |
| Price path uses its own random stream | Every controller faces the same market, so differences come from the controller |
| Position closed at the end by walking the book | A large leftover position costs what it would really cost |
| Quotes are not post-only | A late quote can cross the market and pay the taker fee, as it would on an exchange |
