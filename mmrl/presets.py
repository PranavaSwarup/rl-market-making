"""Market regimes and the experiment grid. Every paper number starts here."""

from ._core import CONFIG_FIELDS, Config, ShieldMode

LATENCIES = (0, 1, 3, 5, 10)
SEEDS = (0, 1, 2, 3, 4)

REGIMES = {
    # Stationary Poisson flow, Gaussian price: the world Avellaneda-Stoikov assumes.
    "calm": {},
    # Volatility triples, depth thins and spreads widen for about 60 steps at a time.
    "volatile": dict(spike_prob=0.005),
    # Informed traders sweep one side for about 20 steps, starting 3 steps before
    # the price drifts their way.
    "toxic": dict(burst_prob=0.004),
    # Never used in training: both shocks together, longer and stronger, with
    # fat-tailed price moves and less harmless flow to earn from.
    "ood": dict(spike_prob=0.005, burst_prob=0.006, burst_len=30.0, burst_drift=0.7,
                burst_rate=1.5, noise_rate=0.3, tail_df=4),
}
TRAIN_REGIMES = ("calm", "volatile", "toxic")

# NSE intraday equity costs for a stock at Rs 1,500, where one tick is Rs 0.10:
# STT 0.025% on sales = Rs 0.375 = 3.75 ticks; exchange charge 0.00307% per side
# = 0.46 ticks. Brokerage, stamp duty, SEBI fee and GST are left out, so the true
# cost is higher. Rates checked 23 Dec 2026 (NSE/FATAX/73524, NSE/FA/73061).
NSE_COSTS = dict(maker_fee=0.46, taker_fee=0.46, sell_tax=3.75)

SHIELDS = {
    "none": ShieldMode.Off,
    "position": ShieldMode.PositionOnly,
    "inflight": ShieldMode.InFlight,
}


def make_config(regime="calm", latency=0, shield="none", **overrides):
    config = Config()
    for key, value in {**REGIMES[regime], **overrides}.items():
        if key not in CONFIG_FIELDS:
            raise KeyError(f"unknown config field {key!r}")
        setattr(config, key, value)
    config.latency = latency
    config.shield = SHIELDS[shield]
    return config


def training_configs(shield="none", regimes=TRAIN_REGIMES, latencies=LATENCIES, **overrides):
    """The domain-randomisation pool: one config per (regime, latency) pair."""
    return [make_config(r, tau, shield, **overrides) for r in regimes for tau in latencies]
