
import os
import numpy as np
import pandas as pd

from environment import MazeEnvironment


SEEDS = [42, 123, 456, 789, 2026]
MAX_STEPS = 200

def evaluate_agent(algorithm, seed):
    env = MazeEnvironment()

    filename = f"results/{algorithm}_seed_{seed}.npy"
    q_table = np.load(filename)

    state = env.reset()
    total_reward = 0
    done = False

    for step in range(MAX_STEPS):
        # Greedy action: choose the best learned action
        action = int(np.argmax(q_table[state]))

        next_state, reward, done = env.step(action)

        total_reward += reward
        state = next_state

        if done:
            break

    return {
        "algorithm": algorithm,
        "seed": seed,
        "success": int(done),
        "total_reward": total_reward,
        "steps": step + 1
    }


def main():
    results = []

    for algorithm in ["q_learning", "sarsa"]:
        for seed in SEEDS:
            result = evaluate_agent(algorithm, seed)
            results.append(result)

    df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/evaluation_results.csv", index=False)

    print("\nIndependent Evaluation Results")
    print(df.to_string(index=False))

    print("\nPerformance Summary")

    for algorithm, group in df.groupby("algorithm"):
        print(f"\n{algorithm}")

        for metric in ["success", "total_reward", "steps"]:
            values = group[metric].to_numpy(dtype=float)

            mean = np.mean(values)
            std = np.std(values, ddof=1)
            margin = 2.776 * std / np.sqrt(len(values))

            print(
                f"{metric}: {mean:.3f} "
                f"+/- {margin:.3f} (95% CI)"
            )

    print("\nEvaluation saved successfully!")


if __name__ == "__main__":
    main()

