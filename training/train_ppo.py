"""Train a PPO agent on Delay5GSliceEnv-v0 for one complaint delay."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import delay5g
from delay5g.envs.delay5g_slice_env import Delay5GSliceEnv
from delay5g.utils.config import make_default_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-delay PPO training."""

    parser = argparse.ArgumentParser(
        description="Train PPO on Delay5GSliceEnv-v0 for one complaint delay.",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="Complaint delay value for the environment.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=50_000,
        help="Number of PPO training timesteps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for environment and PPO.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODELS_DIR / "ppo_delay_0.zip",
        help="Where to save the trained PPO model.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="PPO optimizer learning rate.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="Rollout steps collected per PPO update.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for PPO updates.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="Generalized advantage estimation lambda.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.0,
        help="Entropy bonus coefficient.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        choices=(0, 1, 2),
        help="Stable-Baselines3 PPO verbosity.",
    )
    return parser.parse_args()


def make_env(delay: int, seed: int) -> Delay5GSliceEnv:
    """Create one monitored Delay5GSliceEnv instance for PPO training."""

    config = make_default_config(
        complaint_delay=delay,
        seed=seed,
    )
    env = Delay5GSliceEnv(config=config)
    return Monitor(env)


def main() -> None:
    """Train PPO, save the model, and print a short summary."""

    args = parse_args()
    model_path = args.model_path.resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)

    env = make_env(delay=args.delay, seed=args.seed)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        seed=args.seed,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        verbose=args.verbose,
    )
    model.learn(total_timesteps=args.timesteps)
    model.save(model_path)

    monitor_return = env.get_episode_rewards()[-1] if env.get_episode_rewards() else None

    print("\nPPO training complete")
    print(f"delay={args.delay}")
    print(f"timesteps={args.timesteps}")
    print(f"seed={args.seed}")
    print(f"learning_rate={args.learning_rate}")
    print(f"n_steps={args.n_steps}")
    print(f"batch_size={args.batch_size}")
    print(f"gamma={args.gamma}")
    print(f"gae_lambda={args.gae_lambda}")
    print(f"ent_coef={args.ent_coef}")
    print(f"model_path={model_path}")
    print(f"last_monitor_episode_reward={monitor_return}")

    env.close()


if __name__ == "__main__":
    main()
