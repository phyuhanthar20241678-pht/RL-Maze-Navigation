
import numpy as np


class QLearningAgent:
    def __init__(
        self,
        state_size=100,
        action_size=4,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01
    ):
        self.q_table = np.zeros((state_size, action_size))

        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        self.action_size = action_size

    def choose_action(self, state):
        # Exploration: choose a random action
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)

        # Exploitation: choose the best known action
        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state, done):

        current_q = self.q_table[state, action]

        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(
                self.q_table[next_state]
            )

        # Q-Learning update formula
        self.q_table[state, action] += self.lr * (
            target_q - current_q
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )

