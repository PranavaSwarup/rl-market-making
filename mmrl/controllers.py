"""Controllers. Each maps a batch of observations to (bid, ask) offsets in ticks."""

import numpy as np

from .envs import LATENCY_FEATURES, action_to_offsets

INVENTORY, TIME_LEFT = 6, 7  # observation indices, see Simulator::observe


class FixedSpread:
    """Quotes the same distance on both sides, whatever happens."""

    def __init__(self, offset):
        self.offset = offset

    def __call__(self, obs):
        return np.full((len(obs), 2), self.offset, dtype=np.float32)


class AvellanedaStoikov:
    """Avellaneda and Stoikov (2008) with constant, pre-calibrated parameters.

    reservation price  r = s - q * gamma * sigma^2 * (T - t)
    total spread       gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)

    `markup` widens each side by a fixed cost. The original model has no fees; this is
    used only for the Indian-cost experiment and is zero elsewhere.
    """

    def __init__(self, gamma, sigma, k, horizon=1000, q_max=20, markup=0.0):
        self.gamma, self.sigma, self.k = gamma, sigma, k
        self.horizon, self.q_max, self.markup = horizon, q_max, markup

    def __call__(self, obs):
        q = obs[:, INVENTORY] * self.q_max
        remaining_variance = self.gamma * self.sigma**2 * obs[:, TIME_LEFT] * self.horizon
        half = 0.5 * remaining_variance + np.log1p(self.gamma / self.k) / self.gamma
        half = half + self.markup
        skew = q * remaining_variance
        # bid = s - skew - half and ask = s - skew + half, written as offsets from s.
        offsets = np.stack([half + skew, half - skew], axis=1)
        return offsets.astype(np.float32)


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
