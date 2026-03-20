import csv
import itertools
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from rl_games.agents.dqn import DQNAgent

# Configuration
ENV_ID = "LunarLander-v3"
EPISODES_TRAIN = 1000  # DQN might be slower per episode, starting lower but adjustable
EPISODES_EVAL = 100
LOG_INTERVAL = 100
OUTPUT_CSV = Path("hyperparameter_search_dqn_results.csv")


def evaluate_agent(agent: DQNAgent, episodes: int = 100) -> tuple[float, float]:
    """
    Evaluates the agent over a number of episodes.
    Returns (mean_reward, max_reward).
    """
    env = gym.make(ENV_ID)
    rewards = []

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)

    env.close()
    return float(np.mean(rewards)), float(np.max(rewards))


def run_search() -> None:
    # Define hyperparameter combinations
    grid = {
        "lr": [1e-3, 5e-4],
        "gamma": [0.99],
        "epsilon_decay": [0.995, 0.99],
        "batch_size": [64, 128],
        "target_update_freq": [10, 20],
        "hidden": [128, 256],
    }

    # Generate all combinations
    keys, values = zip(*grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"Starting DQN hyperparameter search: {len(combinations)} combinations found.")
    print(f"Training for {EPISODES_TRAIN} episodes, evaluating for {EPISODES_EVAL} episodes.\n")

    # CSV setup
    header = list(grid.keys()) + ["avg_reward_train", "avg_reward_test", "best_test_reward"]
    file_exists = OUTPUT_CSV.exists()

    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()

        for i, params in enumerate(combinations, 1):
            print(f"--- Test {i}/{len(combinations)}: {params} ---")

            # 1. Initialize fresh agent
            agent = DQNAgent(
                env_id=ENV_ID,
                lr=params["lr"],
                gamma=params["gamma"],
                epsilon_decay=params["epsilon_decay"],
                batch_size=params["batch_size"],
                target_update_freq=params["target_update_freq"],
                hidden=params["hidden"],
            )

            # 2. Train
            train_rewards = agent.train(total_episodes=EPISODES_TRAIN, log_interval=LOG_INTERVAL)
            avg_train = np.mean(train_rewards[-LOG_INTERVAL:]) if len(train_rewards) >= LOG_INTERVAL else np.mean(train_rewards)

            # 3. Evaluate
            avg_test, best_test = evaluate_agent(agent, EPISODES_EVAL)

            print(f"Result: Avg Train (last {LOG_INTERVAL}): {avg_train:.2f} | Avg Test: {avg_test:.2f} | Best Test: {best_test:.2f}\n")

            # 4. Save result
            row = params.copy()
            row["avg_reward_train"] = round(float(avg_train), 2)
            row["avg_reward_test"] = round(float(avg_test), 2)
            row["best_test_reward"] = round(float(best_test), 2)
            writer.writerow(row)
            f.flush()

    print(f"\nSearch complete. Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_search()
