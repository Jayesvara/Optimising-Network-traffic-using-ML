import numpy as np
import random

# Number of paths
num_paths = 3

# Q-table: states x actions
# State = congestion level (0: low, 1: medium, 2: high)
Q = np.zeros((3, num_paths))

# Hyperparameters
alpha = 0.1     # learning rate
gamma = 0.9     # discount factor
epsilon = 0.3   # exploration rate

# Simulated congestion for each path
def get_congestion():
    return [random.randint(0, 2) for _ in range(num_paths)]

# Training
for episode in range(200):
    congestion = get_congestion()
    state = min(congestion)  # network state

    # Exploration vs exploitation
    if random.uniform(0, 1) < epsilon:
        action = random.randint(0, num_paths - 1)
    else:
        action = np.argmax(Q[state])

    # Reward: less congestion is better
    reward = 2 - congestion[action]

    # Update Q-table
    Q[state, action] += alpha * (reward + gamma * np.max(Q[state]) - Q[state, action])

print("Learned Q-table:")
print(Q)
