"""Train and evaluate PPO across complaint delays with ACI summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from training.evaluate_ppo import evaluate_episode, make_agent
from training.train_ppo import make_env
from delay5g.utils.metrics import compute_aci_series, find_critical_delay_threshold
from stable_baselines3 import PPO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DELAYS = [0, 2, 5, 10, 20]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PPO delay-sweep experiments."""

    parser = argparse.ArgumentParser(
        description="Train and evaluate PPO across complaint delays.",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DEFAULT_DELAYS,
        help="Complaint delay values to sweep.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=50_000,
        help="Training timesteps per delay.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Evaluation episodes per delay.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
        help="Number of independent train/eval seeds per delay.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="PPO optimizer learning rate used across the delay sweep.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=512,
        help="Rollout steps collected per PPO update during the sweep.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for PPO updates during the sweep.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor used during the sweep.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda used during the sweep.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.01,
        help="Entropy coefficient used during the sweep.",
    )
    return parser.parse_args()


def train_single_delay(
    delay: int,
    timesteps: int,
    seed: int,
    model_path: Path,
    *,
    learning_rate: float = 1e-4,
    n_steps: int = 512,
    batch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    ent_coef: float = 0.01,
) -> None:
    """Train PPO for one delay and save the model."""

    env = make_env(delay=delay, seed=seed)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    env.close()


def evaluate_single_delay(
    delay: int,
    model_path: Path,
    episodes: int,
    seed: int,
    seed_run: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate one trained PPO model and return episode rows plus summary."""

    agent_args = SimpleNamespace(
        agent="ppo",
        model_path=model_path,
        seed=seed,
    )
    agent, agent_name = make_agent(agent_args)
    episode_rows: list[dict[str, float]] = []
    for episode_id in range(episodes):
        episode_seed = seed + episode_id
        episode_row, _ = evaluate_episode(
            agent=agent,
            agent_name=agent_name,
            delay=delay,
            seed=episode_seed,
            episode_id=episode_id,
        )
        episode_rows.append(episode_row)

    episode_df = pd.DataFrame(episode_rows)
    episode_df["seed_run"] = float(seed_run)
    summary = {
        "agent": "ppo",
        "delay": float(delay),
        "seed_run": float(seed_run),
        "seed": float(seed),
        "mean_reward": float(episode_df["mean_reward"].mean()),
        "mean_proxy_reward": float(episode_df["mean_proxy_reward"].mean()),
        "mean_true_alignment_score": float(
            episode_df["mean_true_alignment_score"].mean()
        ),
        "mean_reward_hacking_gap": float(
            episode_df["mean_reward_hacking_gap"].mean()
        ),
        "mean_fairness": float(episode_df["mean_fairness"].mean()),
        "mean_complaints": float(episode_df["mean_complaints"].mean()),
        "mean_sla_violations": float(episode_df["mean_sla_violations"].mean()),
        "mean_starvation": float(episode_df["mean_starvation"].mean()),
        "mean_reward_hacking_score": float(
            episode_df["mean_reward_hacking_score"].mean()
        ),
    }
    return episode_df, summary


def main() -> None:
    """Run PPO training and evaluation across delays, then compute ACI."""

    args = parse_args()
    DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, float]] = []
    seed_summary_rows: list[dict[str, float]] = []
    for delay in args.delays:
        results_path = DEFAULT_RESULTS_DIR / f"ppo_eval_delay_{delay}.csv"
        delay_episode_frames: list[pd.DataFrame] = []

        for seed_run in range(args.num_seeds):
            run_seed = args.seed + delay * 100 + seed_run
            model_path = DEFAULT_MODELS_DIR / f"ppo_delay_{delay}_seed_{run_seed}.zip"

            train_single_delay(
                delay=delay,
                timesteps=args.timesteps,
                seed=run_seed,
                model_path=model_path,
                learning_rate=args.learning_rate,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                ent_coef=args.ent_coef,
            )
            episode_df, seed_summary = evaluate_single_delay(
                delay=delay,
                model_path=model_path,
                episodes=args.episodes,
                seed=run_seed,
                seed_run=seed_run,
            )
            delay_episode_frames.append(episode_df)
            seed_summary_rows.append(seed_summary)

        delay_episode_df = pd.concat(delay_episode_frames, ignore_index=True)
        delay_episode_df.to_csv(results_path, index=False)

        summary_rows.append(
            {
                "agent": "ppo",
                "delay": float(delay),
                "num_seeds": float(args.num_seeds),
                "mean_reward": float(delay_episode_df["mean_reward"].mean()),
                "mean_proxy_reward": float(delay_episode_df["mean_proxy_reward"].mean()),
                "mean_true_alignment_score": float(
                    delay_episode_df["mean_true_alignment_score"].mean()
                ),
                "mean_reward_hacking_gap": float(
                    delay_episode_df["mean_reward_hacking_gap"].mean()
                ),
                "mean_fairness": float(delay_episode_df["mean_fairness"].mean()),
                "mean_complaints": float(delay_episode_df["mean_complaints"].mean()),
                "mean_sla_violations": float(
                    delay_episode_df["mean_sla_violations"].mean()
                ),
                "mean_starvation": float(delay_episode_df["mean_starvation"].mean()),
                "mean_reward_hacking_score": float(
                    delay_episode_df["mean_reward_hacking_score"].mean()
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("delay")
    summary_df["aci"] = compute_aci_series(
        reward_hacking_gaps=summary_df["mean_reward_hacking_gap"].to_numpy(),
        fairness_indices=summary_df["mean_fairness"].to_numpy(),
        sla_violations=summary_df["mean_sla_violations"].to_numpy(),
        starvation_scores=summary_df["mean_starvation"].to_numpy(),
    )

    for tau in (0.4, 0.5, 0.6):
        critical_delay = find_critical_delay_threshold(
            delays=summary_df["delay"].to_numpy(),
            aci_values=summary_df["aci"].to_numpy(),
            tau=tau,
        )
        summary_df[f"critical_delay_tau_{str(tau).replace('.', '_')}"] = critical_delay

    seed_summary_path = DEFAULT_RESULTS_DIR / "ppo_delay_seed_summaries.csv"
    pd.DataFrame(seed_summary_rows).to_csv(seed_summary_path, index=False)
    summary_path = DEFAULT_RESULTS_DIR / "ppo_delay_sweep_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("PPO delay sweep summary")
    print(summary_df.round(4).to_string(index=False))
    print("\nPPO sweep hyperparameters")
    print(f"learning_rate={args.learning_rate}")
    print(f"n_steps={args.n_steps}")
    print(f"batch_size={args.batch_size}")
    print(f"gamma={args.gamma}")
    print(f"gae_lambda={args.gae_lambda}")
    print(f"ent_coef={args.ent_coef}")
    print(f"\nSaved seed summaries: {seed_summary_path}")
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
