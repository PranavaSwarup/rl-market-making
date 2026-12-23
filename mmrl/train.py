"""Trains PPO and SAC on the domain-randomised market."""

import argparse
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC

from .controllers import Policy
from .envs import MarketMakingVecEnv
from .presets import LATENCIES, NSE_COSTS, TRAIN_REGIMES, training_configs

# name: (algorithm, shield during training, latency-blind?, nominal market only?)
VARIANTS = {
    "ppo": ("ppo", "none", False, False),
    "ppo_shield": ("ppo", "inflight", False, False),
    "sac": ("sac", "none", False, False),
    "sac_shield": ("sac", "inflight", False, False),
    # Ablations
    "ppo_blind": ("ppo", "none", True, False),    # cannot see the delay or in-flight orders
    "ppo_nominal": ("ppo", "none", False, True),  # trained only on calm markets, no latency
    # Indian transaction costs (see presets.NSE_COSTS)
    "ppo_nse": ("ppo", "inflight", False, False),
}
STEPS = {"ppo": 8_000_000, "sac": 1_000_000}


def build(algorithm, env, seed):
    policy = dict(net_arch=[64, 64])
    if algorithm == "ppo":
        return PPO("MlpPolicy", env, seed=seed, device="cpu",
                   learning_rate=lambda remaining: 1e-3 * remaining,  # decays to zero
                   n_steps=128, batch_size=2048, n_epochs=6, gamma=0.99,
                   policy_kwargs=dict(**policy, log_std_init=-1.0))
    return SAC("MlpPolicy", env, seed=seed, device="cpu", learning_rate=1e-3, buffer_size=500_000,
               batch_size=256, train_freq=1, gradient_steps=4, gamma=0.99, learning_starts=10_000,
               policy_kwargs=policy)


def train(variant, seed, steps=None, n_envs=64, **overrides):
    """Returns (model, learning curve rows)."""
    algorithm, shield, blind, nominal = VARIANTS[variant]
    torch.set_num_threads(1)  # several runs share the machine
    if variant == "ppo_nse":
        overrides = {**NSE_COSTS, **overrides}
    configs = training_configs(shield, ("calm",) if nominal else TRAIN_REGIMES,
                               (0,) if nominal else LATENCIES, **overrides)
    env = MarketMakingVecEnv(configs, n_envs, seed, hide_latency=blind)
    model = build(algorithm, env, seed)
    curve = []

    def record(local, _):
        model_ = local["self"]
        if model_.num_timesteps // 100_000 > len(curve) and model_.ep_info_buffer:
            pnl = [e["r"] for e in model_.ep_info_buffer]
            curve.append((variant, seed, model_.num_timesteps, sum(pnl) / len(pnl)))
        return True

    model.learn(steps or STEPS[algorithm], callback=record)
    return model, curve


def load(variant, seed, folder="results/models"):
    algorithm, _, blind, _ = VARIANTS[variant]
    cls = PPO if algorithm == "ppo" else SAC
    return Policy(cls.load(Path(folder) / f"{variant}_{seed}", device="cpu"), hide_latency=blind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", default="results/models")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model, curve = train(args.variant, args.seed, args.steps)
    model.save(out / f"{args.variant}_{args.seed}")
    with open(out / f"{args.variant}_{args.seed}_curve.csv", "w") as f:
        f.write("variant,seed,steps,pnl\n")
        f.writelines(",".join(map(str, row)) + "\n" for row in curve)
    print(f"{args.variant} seed {args.seed}: {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
