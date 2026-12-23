"""Controllers. Each maps a batch of observations to (bid, ask) offsets in ticks."""

import numpy as np

from .envs import LATENCY_FEATURES, action_to_offsets

FLOW, INVENTORY, TIME_LEFT = 3, 6, 7  # observation indices, see Simulator::observe


class FixedSpread:
    """Quotes the same distance on both sides, whatever happens."""

    def __init__(self, offset):
        self.offset = offset

    def __call__(self, obs):
        return np.full((len(obs), 2), self.offset, dtype=np.float32)


class AvellanedaStoikov:
    """Avellaneda and Stoikov (2008) with constant, pre-calibrated parameters.

    reservation price  r = s - q * gamma * sigma^2 * tau
    total spread       gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)

    tau is the time left, T - t, in the original model. Over a long episode that
    makes the quotes far too inventory-averse at the start and careless at the end,
    so passing `horizon_left` fixes tau to a constant: the stationary variant.

    `flow_skew` also shifts both quotes by that many ticks per unit of the signed-flow
    feature, a simple defence against informed traders. `markup` widens each side by a
    fixed cost; the original model has no fees. Both are extensions, off by default.
    """

    def __init__(self, gamma, sigma, k, horizon_left=None, flow_skew=0.0, markup=0.0,
                 horizon=1000, q_max=20):
        self.gamma, self.sigma, self.k = gamma, sigma, k
        self.horizon_left, self.flow_skew, self.markup = horizon_left, flow_skew, markup
        self.horizon, self.q_max = horizon, q_max

    def __call__(self, obs):
        q = obs[:, INVENTORY] * self.q_max
        tau = (obs[:, TIME_LEFT] * self.horizon if self.horizon_left is None
               else np.full(len(obs), self.horizon_left))
        risk = self.gamma * self.sigma**2 * tau
        half = 0.5 * risk + np.log1p(self.gamma / self.k) / self.gamma + self.markup
        # bid = s - skew - half and ask = s - skew + half, written as offsets from s.
        skew = q * risk - self.flow_skew * obs[:, FLOW]
        return np.stack([half + skew, half - skew], axis=1).astype(np.float32)


class Policy:
    """A trained Stable-Baselines3 model, acting deterministically."""

    def __init__(self, model, hide_latency=False):
        self.model, self.hide_latency = model, hide_latency

    def __call__(self, obs):
        if self.hide_latency:
            obs = obs.copy()
            obs[:, LATENCY_FEATURES] = 0.0
        action, _ = self.model.predict(obs, deterministic=True)
        return action_to_offsets(action)
