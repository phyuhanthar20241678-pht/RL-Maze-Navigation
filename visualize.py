
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from environment import MazeEnvironment


SEEDS = [42, 123, 456, 789, 2026]
ALGORITHMS = ["Q-Learning", "SARSA"]

os.makedirs("results", exist_ok=True)


# --------------------------------------------------
# Figure 1: Learning Curves
# --------------------------------------------------

def plot_learning_curves():
    df = pd.read_csv("results/training_results.csv")

    df = df.sort_values(["algorithm", "seed", "episode"])

    # Calculate a rolling average for each seed
    df["rolling_reward"] = (
        df.groupby(["algorithm", "seed"])["total_reward"]
        .transform(lambda x: x.rolling(50, min_periods=1).mean())
    )

    plt.figure(figsize=(10, 6))

    for algorithm in ALGORITHMS:
        group = df[df["algorithm"] == algorithm]

        stats = group.groupby("episode")["rolling_reward"].agg(
            ["mean", "std", "count"]
        )

        margin = 2.776 * stats["std"] / np.sqrt(stats["count"])

        plt.plot(
            stats.index,
            stats["mean"],
            label=algorithm
        )

        plt.fill_between(
            stats.index,
            stats["mean"] - margin,
            stats["mean"] + margin,
            alpha=0.2
        )

    plt.xlabel("Episode")
    plt.ylabel("Average Reward (50-episode window)")
    plt.title("Learning Curves: Q-Learning vs SARSA")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("results/learning_curves.png", dpi=300)
    plt.close()

    print("Saved: learning_curves.png")


# --------------------------------------------------
# Figure 2: Independent Evaluation Comparison
# --------------------------------------------------

def plot_evaluation_comparison():
    df = pd.read_csv("results/evaluation_results.csv")

    metrics = [
        ("success", "Success Rate"),
        ("total_reward", "Total Reward"),
        ("steps", "Steps to Goal")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    for ax, (metric, title) in zip(axes, metrics):

        means = []
        margins = []

        for algorithm in ["q_learning", "sarsa"]:
            values = df[df["algorithm"] == algorithm][metric].to_numpy(
                dtype=float
            )

            means.append(np.mean(values))
            margins.append(
                2.776 * np.std(values, ddof=1) / np.sqrt(len(values))
            )

        bars = ax.bar(
            ["Q-Learning", "SARSA"],
            means,
            yerr=margins,
            capsize=5
        )

        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom"
            )

    fig.suptitle("Independent Evaluation Comparison")
    plt.tight_layout()

    plt.savefig("results/evaluation_comparison.png", dpi=300)
    plt.close()

    print("Saved: evaluation_comparison.png")


# --------------------------------------------------
# Figure 3: Learned Navigation Paths
# --------------------------------------------------

def get_learned_path(algorithm, seed=42):
    env = MazeEnvironment()

    filename = f"results/{algorithm}_seed_{seed}.npy"
    q_table = np.load(filename)

    state = env.reset()
    path = [env.agent_position]

    visited = set()
    done = False

    for _ in range(200):
        action = int(np.argmax(q_table[state]))

        next_state, reward, done = env.step(action)

        state = next_state
        path.append(env.agent_position)

        if done:
            break

        if (state, action) in visited:
            break

        visited.add((state, action))

    return path, done


def plot_learned_paths():
    env = MazeEnvironment()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, algorithm in zip(
        axes, ["q_learning", "sarsa"]
    ):
        path, success = get_learned_path(algorithm)

        maze = np.zeros((env.rows, env.cols))

        for row, col in env.obstacles:
            maze[row, col] = 1

        ax.imshow(maze, cmap="Greys", vmin=0, vmax=1)

        rows = [position[0] for position in path]
        cols = [position[1] for position in path]

        ax.plot(cols, rows, marker="o", linewidth=2)

        ax.scatter(0, 0, marker="s", s=100, label="Start")
        ax.scatter(9, 9, marker="*", s=200, label="Goal")

        ax.set_title(
            f"{algorithm.replace('_', ' ').title()}\n"
            f"Success: {success}, Steps: {len(path) - 1}"
        )

        ax.set_xticks(range(env.cols))
        ax.set_yticks(range(env.rows))
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("Learned Maze Navigation Paths")
    plt.tight_layout()

    plt.savefig("results/learned_paths.png", dpi=300)
    plt.close()

    print("Saved: learned_paths.png")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("Generating experimental graphs...\n")

    plot_learning_curves()
    plot_evaluation_comparison()
    plot_learned_paths()

    print("\nAll graphs generated successfully!")
    print("Check the results folder.")

