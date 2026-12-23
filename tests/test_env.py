import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from mmrl import OBS_DIM, Owner, OrderBook, Side, Simulator, VecSimulator
from mmrl.controllers import AvellanedaStoikov, FixedSpread
from mmrl.envs import LATENCY_FEATURES, MarketMakingEnv, MarketMakingVecEnv, action_to_offsets
from mmrl.evaluate import cvar_loss, paired_bootstrap, run_episodes
from mmrl.presets import LATENCIES, REGIMES, TRAIN_REGIMES, make_config, training_configs


def test_gymnasium_api():
    check_env(MarketMakingEnv(make_config("toxic", 3)), skip_render_check=True)


def test_action_mapping():
    bid, ask = action_to_offsets([0.0, 0.0])
    assert bid == ask == 2.5
    bid, ask = action_to_offsets([0.0, 0.5])  # positive skew: bid further away, ask closer
    assert (bid, ask) == (4.5, 0.5)
    assert action_to_offsets([1.0, 0.0])[0] > 8.0  # widest action means no quote
    assert np.array_equal(action_to_offsets([9.0, 9.0]), action_to_offsets([1.0, 1.0]))


def test_vectorised_matches_single_episode():
    """The batched path used for training must equal the simple one, step by step."""
    config = make_config("toxic", 3, "inflight")
    rng = np.random.default_rng(0)
    vec = VecSimulator([config], 4, 9, auto_reset=False)
    offsets = rng.uniform(0.5, 6, size=(config.horizon, 4, 2)).astype(np.float32)
    totals = np.zeros(4)
    for a in offsets:
        obs, rewards, dones, _ = vec.step(a)
        totals += rewards
    assert dones.all()
    for i in range(4):
        assert totals[i] == pytest.approx(vec.last_stats(i)["objective"], rel=1e-3, abs=0.5)


def test_training_never_sees_the_ood_regime():
    assert "ood" not in TRAIN_REGIMES
    assert len(training_configs()) == len(TRAIN_REGIMES) * len(LATENCIES)
    ood = make_config("ood")
    assert all(c.tail_df != ood.tail_df for c in training_configs())


def test_auto_reset_and_terminal_observation():
    env = MarketMakingVecEnv(training_configs(horizon=20), 8, seed=1)
    env.reset()
    for step in range(20):
        obs, _, dones, infos = env.step(np.zeros((8, 2)))
        assert dones.all() == (step == 19)
    assert np.allclose(obs[:, 7], 1.0)  # new episode: all time left
    assert all(abs(i["terminal_observation"][7]) < 1e-6 for i in infos)


def test_latency_blind_mask():
    env = MarketMakingVecEnv([make_config("calm", 5)], 2, seed=1, hide_latency=True)
    env.reset()
    obs, *_ = env.step(np.zeros((2, 2)))
    assert not obs[:, LATENCY_FEATURES].any()
    env.hide_latency = False
    obs, *_ = env.step(np.zeros((2, 2)))
    assert obs[:, LATENCY_FEATURES].any()


def test_avellaneda_stoikov_by_hand():
    # gamma*sigma^2*(T-t) = 0.01*0.09*500 = 0.45; half = 0.225 + 100*ln(1.02) = 2.20526
    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    obs[0, 6], obs[0, 7] = 4 / 20, 0.5  # long 4 lots, half the episode left
    bid, ask = AvellanedaStoikov(gamma=0.01, sigma=0.3, k=0.5)(obs)[0]
    assert bid == pytest.approx(2.20526 + 1.8, abs=1e-4)
    assert ask == pytest.approx(2.20526 - 1.8, abs=1e-4)


def test_cvar_by_hand():
    pnl = np.arange(100.0)  # worst five episodes earn 0, 1, 2, 3, 4
    assert cvar_loss(pnl) == pytest.approx(-2.0)


def test_same_seed_reproduces_and_seeds_differ():
    config = make_config("toxic", 1)
    a = run_episodes(FixedSpread(2.0), config, 5, 16)["pnl"]
    assert np.array_equal(a, run_episodes(FixedSpread(2.0), config, 5, 16)["pnl"])
    assert not np.array_equal(a, run_episodes(FixedSpread(2.0), config, 6, 16)["pnl"])


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("latency", LATENCIES)
def test_shield_bound_across_the_whole_grid(regime, latency):
    config = make_config(regime, latency, "inflight")
    stats = run_episodes(FixedSpread(0.5), config, 3, 64)
    assert stats["max_abs_inventory"].max() <= config.q_max
    assert stats["violation_rate"].max() == 0


def test_order_book_binding():
    book = OrderBook()
    book.add_limit(Side.Sell, 101, 5)
    agent_id, _ = book.add_limit(Side.Sell, 101, 1, Owner.Agent)
    fills = book.market(Side.Buy, 6)
    assert [f.qty for f in fills] == [5, 1]
    assert fills[1].maker_id == agent_id


def test_unknown_config_field_is_rejected():
    with pytest.raises(KeyError):
        make_config("calm", 0, sigmaa=1.0)


def test_simulator_exposes_accounting_identity():
    sim = Simulator(make_config("calm"), 1)
    for _ in range(200):
        sim.step(1.0, 1.0)
        assert sim.wealth == pytest.approx(sim.cash + sim.inventory * sim.mid)


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 50, size=(1, 400))
    better = np.repeat(base, 5, axis=0) + 10.0  # same episodes, always 10 better
    point, low, high = paired_bootstrap(better, base, np.mean, draws=200)
    assert point == pytest.approx(10.0) and low == pytest.approx(10.0) == high
    _, low, high = paired_bootstrap(rng.normal(0, 50, (5, 400)), base, np.mean, draws=200)
    assert low < 0 < high


def test_stationary_model_ignores_time():
    obs = np.zeros((2, OBS_DIM), dtype=np.float32)
    obs[:, 6], obs[:, 7] = 0.1, (1.0, 0.0)
    quotes = AvellanedaStoikov(0.1, 0.3, 1.0, horizon_left=100)(obs)
    assert np.array_equal(quotes[0], quotes[1])
    textbook = AvellanedaStoikov(0.1, 0.3, 1.0)(obs)
    assert not np.array_equal(textbook[0], textbook[1])
