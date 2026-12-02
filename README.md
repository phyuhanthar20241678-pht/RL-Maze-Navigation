# Intelligent Maze Navigation Using Reinforcement Learning

## 1. Project Overview
This project implements and compares two reinforcement learning algorithms, Q-Learning and SARSA, for solving a custom 10x10 maze navigation problem.

The objective is to train an agent to find the goal while avoiding obstacles and minimizing unnecessary movements.

## 2. Environment
- Grid size: 10x10
- Start position: (0, 0)
- Goal position: (9, 9)
- Obstacles: 11 fixed cells
- States: 100
- Actions: Up, Down, Left, Right

### Reward System
- Reaching the goal: +100
- Normal movement: -1
- Hitting a wall: -5
- Hitting an obstacle: -10

## 3. Algorithms
### Q-Learning
An off-policy reinforcement learning algorithm that updates its Q-values using the maximum estimated future reward.

### SARSA
An on-policy reinforcement learning algorithm that updates its Q-values using the next action selected by the current policy.

## 4. Experimental Settings
- Episodes: 1,000 per training run
- Maximum steps per episode: 200
- Learning rate: 0.1
- Discount factor: 0.99
- Initial epsilon: 1.0
- Epsilon decay: 0.995
- Minimum epsilon: 0.01
- Random seeds: 42, 123, 456, 789, 2026

Each algorithm was trained independently using five random seeds.

# Intelligent Maze Navigation Using Reinforcement Learning

## 1. Project Overview
This project implements and compares two reinforcement learning algorithms, Q-Learning and SARSA, for solving a custom 10x10 maze navigation problem.

The objective is to train an agent to find the goal while avoiding obstacles and minimizing unnecessary movements.

## 2. Environment
- Grid size: 10x10
- Start position: (0, 0)
- Goal position: (9, 9)
- Obstacles: 11 fixed cells
- States: 100
- Actions: Up, Down, Left, Right

### Reward System
- Reaching the goal: +100
- Normal movement: -1
- Hitting a wall: -5
- Hitting an obstacle: -10

## 3. Algorithms
### Q-Learning
An off-policy reinforcement learning algorithm that updates its Q-values using the maximum estimated future reward.

### SARSA
An on-policy reinforcement learning algorithm that updates its Q-values using the next action selected by the current policy.

## 4. Experimental Settings
- Episodes: 1,000 per training run
- Maximum steps per episode: 200
- Learning rate: 0.1
- Discount factor: 0.99
- Initial epsilon: 1.0
- Epsilon decay: 0.995
- Minimum epsilon: 0.01
- Random seeds: 42, 123, 456, 789, 2026

Each algorithm was trained independently using five random seeds.

## 5. Evaluation Results
Both algorithms achieved:
- Success rate: 100%
- Average reward: 83
- Average steps: 18

Both algorithms successfully reached the goal in all five independent evaluations.

## 6. Project Structure
- environment.py: Maze environment
- q_learning.py: Q-Learning implementation
- sarsa.py: SARSA implementation
- train.py: Training process
- evaluate.py: Independent evaluation
- visualize.py: Result visualization
- results/: Training data, evaluation data, trained Q-tables, and graphs

## 7. How to Run

Install dependencies:

    pip install numpy matplotlib pandas seaborn

Train the agents:

    python3 train.py

Evaluate trained agents:

    python3 evaluate.py

Generate visualizations:

    python3 visualize.py

## 8. Conclusion

Both Q-Learning and SARSA successfully learned to navigate the maze and reached the goal in 18 steps during evaluation.

In this experiment, both algorithms achieved identical performance. Therefore, neither algorithm demonstrated a clear advantage in this particular maze environment.
