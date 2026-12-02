
import os
import numpy as np
import pandas as pd

from environment import MazeEnvironment
from q_learning import QLearningAgent
from sarsa import SARSAAgent


EPISODES = 1000
MAX_STEPS = 200

RANDOM_SEEDS = [42, 123, 456, 789, 2026]


def train_q_learning(seed):
    np.random.seed(seed)

    env = MazeEnvironment()
    agent = QLearningAgent()

    records = []

    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        done = False

        for step in range(MAX_STEPS):
            action = agent.choose_action(state)

            next_state, reward, done = env.step(action)

            agent.learn(
                state, action, reward,
                next_state, done
            )

            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()

        records.append({
            "algorithm": "Q-Learning",
            "seed": seed,
            "episode": episode + 1,
            "total_reward": total_reward,
            "steps": step + 1,
            "success": int(done),
            "epsilon": agent.epsilon
        })

    # Save the trained Q-table
    np.save(
        f"results/q_learning_seed_{seed}.npy",
        agent.q_table
    )

    return records


def train_sarsa(seed):
    np.random.seed(seed)

    env = MazeEnvironment()
    agent = SARSAAgent()

    records = []

    for episode in range(EPISODES):
        state = env.reset()
        action = agent.choose_action(state)

        total_reward = 0
        done = False

        for step in range(MAX_STEPS):
            next_state, reward, done = env.step(action)

            if done:
                agent.learn(
                    state, action, reward,
                    next_state, None, True
                )

                total_reward += reward
                break

            next_action = agent.choose_action(next_state)

            agent.learn(
                state, action, reward,
                next_state, next_action, False
            )

            state = next_state
            action = next_action

            total_reward += reward

        agent.decay_epsilon()

        records.append({
            "algorithm": "SARSA",
            "seed": seed,
            "episode": episode + 1,
            "total_reward": total_reward,
            "steps": step + 1,
            "success": int(done),
            "epsilon": agent.epsilon
        })

    # Save the trained Q-table
    np.save(
        f"results/sarsa_seed_{seed}.npy",
        agent.q_table
    )

    return records


def main():
    # Create results folder
    os.makedirs("results", exist_ok=True)

    all_results = []

    for seed in RANDOM_SEEDS:
        print(f"\nTraining with random seed: {seed}")

        q_results = train_q_learning(seed)
        sarsa_results = train_sarsa(seed)

        all_results.extend(q_results)
        all_results.extend(sarsa_results)

        print("Q-Learning and SARSA completed.")

    # Save training data
    df = pd.DataFrame(all_results)

    df.to_csv(
        "results/training_results.csv",
        index=False
    )

    print("\nTraining completed!")

    # Calculate final 100 episode performance
    recent = df[df["episode"] > EPISODES - 100]

    summary = recent.groupby("algorithm").agg(
        success_rate=("success", "mean"),
        average_reward=("total_reward", "mean"),
        average_steps=("steps", "mean")
    )

    print("\nPerformance during the last 100 episodes:")
    print(summary)

    print("\nSaved files:")
    print("- results/training_results.csv")
    print("- 10 trained Q-table models")


if __name__ == "__main__":
    main()

