"""Historical replay of one day of Nasdaq data in LOBSTER format.

LOBSTER gives free sample files at https://lobsterdata.com (level 5, 21 June 2012).
The files are not included in this repository. Put a pair of them in one folder:

    <TICKER>_2012-06-21_34200000_57600000_message_5.csv
    <TICKER>_2012-06-21_34200000_57600000_orderbook_5.csv

The agents know only the simulator's units, so the recording is rescaled to match:
prices are grouped into coarser ticks so that the median spread is 4, and shares
into lots so that the mean market order is 4. Both factors come from the first hour,
which is then left out of the test.
"""

from pathlib import Path

import numpy as np

from ._core import Side, Tape

OPEN, FIRST_TEST_SECOND, CLOSE = 34_200, 37_800, 57_600
SPREAD_TICKS, ORDER_LOTS = 4, 4  # the simulator's calm-market values
LEVELS, DEFAULT_DEPTH = 8, 5
VISIBLE_EXECUTION = 4


def read_lobster(folder, ticker):
    """Returns (messages, book). Prices are in cents."""
    files = {k: sorted(Path(folder).glob(f"{ticker}_*_{k}_5.csv")) for k in ("message", "orderbook")}
    if not all(files.values()):
        raise FileNotFoundError(f"no LOBSTER level-5 files for {ticker} in {folder}")
    messages = np.loadtxt(files["message"][0], delimiter=",", usecols=range(6))
    book = np.loadtxt(files["orderbook"][0], delimiter=",").reshape(len(messages), 5, 4)
    book[:, :, [0, 2]] /= 100.0  # LOBSTER prices are dollars times 10,000
    return messages, book


def market_orders(messages):
    """(time, side, shares). Executions with one timestamp and side are one market order."""
    orders = []
    for time, kind, _, size, _, direction in messages:
        if kind != VISIBLE_EXECUTION:
            continue
        side = Side.Buy if direction == -1 else Side.Sell  # direction is the resting order's
        if orders and orders[-1][0] == time and orders[-1][1] == side:
            orders[-1][2] += size
        else:
            orders.append([time, side, size])
    return orders


def scale(messages, book):
    """(cents per tick, shares per lot), measured on the first hour only."""
    first_hour = messages[:, 0] < FIRST_TEST_SECOND
    at = np.searchsorted(messages[first_hour, 0], np.arange(OPEN + 1, FIRST_TEST_SECOND)) - 1
    at = np.maximum(at, 0)
    spread = np.median(book[at, 0, 0] - book[at, 0, 2])
    size = np.mean([o[2] for o in market_orders(messages[first_hour])])
    return max(1, round(spread / SPREAD_TICKS)), max(1, round(size / ORDER_LOTS))


def coarse_levels(row, tick, lot):
    """One recorded book row as simulator levels. Bids round down and asks round up,
    so grouping never shows a better price than the real one."""
    out = []
    for side, price_col, sign in ((Side.Buy, 2, -1), (Side.Sell, 0, 1)):
        shares = {}
        for price, size in zip(row[:, price_col], row[:, price_col + 1]):
            if size <= 0 or not 0 < price < 1e6:  # LOBSTER pads missing levels
                continue
            p = int(np.floor(price / tick) if side == Side.Buy else np.ceil(price / tick))
            shares[p] = shares.get(p, 0) + size
        best = min(shares) if side == Side.Sell else max(shares)
        deepest = max(abs(p - best) for p in shares)
        for i in range(LEVELS):
            p = best + sign * i
            if p in shares:
                out.append((side, p, max(1, round(shares[p] / lot))))
            elif i > deepest:  # beyond the five recorded levels: assume typical depth
                out.append((side, p, DEFAULT_DEPTH))
    return out


def build_tape(messages, book):
    """One step per second. Step s shows the book as of second s and then the market
    orders of the following second, so nothing is visible before it happened."""
    tick, lot = scale(messages, book)
    seconds = np.arange(FIRST_TEST_SECOND, CLOSE)
    rows = np.searchsorted(messages[:, 0], seconds, side="right") - 1
    by_second = {}
    for time, side, size in market_orders(messages):
        by_second.setdefault(int(np.ceil(time)) - 1, []).append((side, max(1, round(size / lot))))
    tape = Tape()
    for s, row in zip(seconds, rows):
        tape.append(coarse_levels(book[row], tick, lot), by_second.get(int(s), []))
    return tape, dict(cents_per_tick=tick, shares_per_lot=lot)


def window_starts(tape, horizon=1000):
    """Non-overlapping test windows. Each needs `horizon` steps after its first book."""
    return list(range(0, len(tape) - horizon, horizon))
