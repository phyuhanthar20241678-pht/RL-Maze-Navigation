
import numpy as np


class MazeEnvironment:
    def __init__(self):
        self.rows = 10
        self.cols = 10

        self.start = (0, 0)
        self.goal = (9, 9)

        self.obstacles = {
            (1, 2), (2, 2), (3, 2),
            (4, 4), (4, 5), (4, 6),
            (6, 3), (7, 3), (8, 3),
            (6, 7), (7, 7)
        }

        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

        self.reset()

    def reset(self):
        self.agent_position = self.start
        self.done = False
        return self.get_state()

    def get_state(self):
        row, col = self.agent_position
        return row * self.cols + col

    def step(self, action):
        if self.done:
            raise ValueError("Episode has already finished. Call reset().")

        row, col = self.agent_position
        dr, dc = self.actions[action]

        new_position = (row + dr, col + dc)

        reward = -1

        # Check boundaries
        if not (0 <= new_position[0] < self.rows and
                0 <= new_position[1] < self.cols):
            new_position = self.agent_position
            reward = -5

        # Check obstacles
        elif new_position in self.obstacles:
            new_position = self.agent_position
            reward = -10

        self.agent_position = new_position

        # Check goal
        if self.agent_position == self.goal:
            reward = 100
            self.done = True

        return self.get_state(), reward, self.done

    def render(self):
        maze = np.full((self.rows, self.cols), ".", dtype=str)

        for obstacle in self.obstacles:
            maze[obstacle] = "#"

        maze[self.goal] = "G"

        row, col = self.agent_position
        maze[row, col] = "A"

        maze[self.start] = "S" if self.agent_position == self.start else maze[self.start]

        print("\n".join(" ".join(line) for line in maze))
        print()

