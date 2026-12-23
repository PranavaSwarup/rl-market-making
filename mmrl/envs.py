"""Gymnasium and Stable-Baselines3 wrappers around the C++ simulator.

An action is two numbers in [-1, 1]:
  a[0] -> half-spread, 0.5 to 8.5 ticks, squared so resolution is finest near the mid
  a[1] -> skew, -4 to +4 ticks; positive skew shifts both quotes down (sell pressure)
giving bid offset = half + skew and ask offset = half - skew. An offset above
8 ticks (`max_offset`) means "no quote on this side".
"""

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from ._core import OBS_DIM, Simulator, VecSimulator
from .presets import make_config

MIN_OFFSET, MAX_EXTRA, MAX_SKEW = 0.5, 8.0, 4.0
REWARD_SCALE = 0.1  # keeps value targets near unit size; metrics use unscaled P&L
LATENCY_FEATURES = slice(14, 20)

OBS_SPACE = gym.spaces.Box(-5.0, 5.0, (OBS_DIM,), np.float32)
ACT_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


def action_to_offsets(action):
    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    half = MIN_OFFSET + MAX_EXTRA * (0.5 * (action[..., 0] + 1.0)) ** 2
    skew = MAX_SKEW * action[..., 1]
    return np.stack([half + skew, half - skew], axis=-1)


class MarketMakingEnv(gym.Env):
    """One episode at a time; the readable reference version of the environment."""

    metadata = {"render_modes": []}
    observation_space = OBS_SPACE
    action_space = ACT_SPACE

    def __init__(self, config=None):
        self.config = config if config is not None else make_config()
        self.sim = Simulator(self.config, 0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(self.config, int(self.np_random.integers(2**63)))
        return self.sim.observe(), {}

    def step(self, action):
        bid, ask = action_to_offsets(action)
        reward, done = self.sim.step(float(bid), float(ask))
        info = self.sim.stats() if done else {}
        return self.sim.observe(), reward * REWARD_SCALE, done, False, info


class MarketMakingVecEnv(VecEnv):
    """A batch of episodes stepped in one C++ call; used for training.

    `hide_latency` zeroes the features describing the delay and the orders still
    travelling, which gives the latency-blind ablation.
    """

    def __init__(self, configs, n_envs, seed, hide_latency=False):
        super().__init__(n_envs, OBS_SPACE, ACT_SPACE)
        self.sim = VecSimulator(list(configs), n_envs, seed, auto_reset=True)
        self.hide_latency = hide_latency

    def _mask(self, obs):
        if self.hide_latency:
            obs[:, LATENCY_FEATURES] = 0.0
        return obs

    def reset(self):
        return self._mask(self.sim.observe())

    def step_async(self, actions):
        self._actions = action_to_offsets(actions)

    def step_wait(self):
        obs, rewards, dones, final_obs = self.sim.step(self._actions)
        dones = dones.astype(bool)
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(dones):
            stats = self.sim.last_stats(int(i))
            infos[i] = {
                # The episode has a fixed length and the agent sees the time left,
                # so this is a true terminal state, not a truncation.
                "terminal_observation": self._mask(final_obs[i:i + 1].copy())[0],
                "TimeLimit.truncated": False,
                "episode": {"r": stats["pnl"], "l": 1000, "t": 0.0},
            }
        return self._mask(obs), rewards * REWARD_SCALE, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(list(self._get_indices(indices)))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))
