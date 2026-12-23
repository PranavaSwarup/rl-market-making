import numpy as np
import pytest

from mmrl import Side, VecSimulator
from mmrl.presets import make_config
from mmrl.replay import build_tape, coarse_levels, market_orders, scale, window_starts


def recording(change_after=None):
    """A synthetic LOBSTER day with one message every 10 seconds and a 40-cent spread."""
    times = np.arange(34_200.5, 57_600, 10)
    n = len(times)
    messages = np.column_stack([times, np.full(n, 4), np.arange(n), np.full(n, 100),
                                np.zeros(n), np.where(np.arange(n) % 2, 1, -1)])
    bid = np.full(n, 10_000.0)
    if change_after is not None:
        bid[times > change_after] += 500
    book = np.zeros((n, 5, 4))
    for i in range(5):
        book[:, i] = np.column_stack([bid + 40 + 10 * i, np.full(n, 200),
                                      bid - 10 * i, np.full(n, 100)])
    return messages, book


def test_split_executions_become_one_market_order():
    rows = [[1.0, 4, 1, 30, 0, -1], [1.0, 4, 2, 20, 0, -1], [2.0, 4, 3, 5, 0, 1],
            [3.0, 5, 0, 99, 0, 1], [4.0, 1, 4, 99, 0, 1]]
    orders = market_orders(np.array(rows, dtype=float))
    assert orders == [[1.0, Side.Buy, 50.0], [2.0, Side.Sell, 5.0]]


def test_scale_matches_simulator_units():
    assert scale(*recording()) == (10, 25)


def test_grouping_never_improves_a_price():
    levels = coarse_levels(np.array([[1007, 50, 998, 50]] + [[999999999, 0, -999999999, 0]] * 4,
                                    dtype=float), tick=10, lot=10)
    bids = [p for side, p, _ in levels if side == Side.Buy]
    asks = [p for side, p, _ in levels if side == Side.Sell]
    assert max(bids) == 99 and min(asks) == 101


def test_replay_does_not_see_the_future():
    def observe(change_after, steps=300):
        tape, _ = build_tape(*recording(change_after))
        sim = VecSimulator(make_config("calm", 3), tape, window_starts(tape)[:1])
        out = []
        for _ in range(steps):
            out.append(np.array(sim.observe()).copy())
            sim.step(np.full((1, 2), 1.0))
        return np.concatenate(out)

    same, changed = observe(None), observe(37_800 + 200)
    assert np.array_equal(same[:200], changed[:200])
    assert not np.array_equal(same, changed)


def test_windows_do_not_overlap():
    tape, _ = build_tape(*recording())
    starts = window_starts(tape)
    assert len(starts) == 19 and np.all(np.diff(starts) == 1000)


def test_missing_files_are_reported(tmp_path):
    from mmrl.replay import read_lobster
    with pytest.raises(FileNotFoundError):
        read_lobster(tmp_path, "AMZN")
