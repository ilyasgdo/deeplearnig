import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import pickle
import json

# ============================================================
# LAB 2 : Q-Learning and SARSA
# ============================================================

class GridWorld:
    def __init__(self, width, height, player_position=None,
                 wall_positions=None, goal_positions=None,
                 cliff_positions=None, marsh_positions=None):
        self.width = width
        self.height = height
        self.init_player_position = player_position if player_position else (0, 0)
        self.player_position = self.init_player_position
        self.wall_positions = wall_positions if wall_positions else []
        self.cliff_positions = cliff_positions if cliff_positions else []
        self.marsh_positions = marsh_positions if marsh_positions else []
        self.goal_positions = goal_positions if goal_positions else []
        self.actions = ["up", "down", "left", "right"]

    def move_player(self, direction):
        x, y = self.player_position
        if direction == "up":
            y = max(0, y - 1)
        elif direction == "down":
            y = min(self.height - 1, y + 1)
        elif direction == "left":
            x = max(0, x - 1)
        elif direction == "right":
            x = min(self.width - 1, x + 1)
        if (x, y) in self.cliff_positions:
            self.player_position = self.init_player_position
        elif (x, y) not in self.wall_positions:
            self.player_position = (x, y)
        return self.player_position in self.goal_positions

    def is_game_over(self):
        return self.player_position in self.goal_positions


class QLearningAgent:
    def __init__(self, grid_world, alpha=0.1, gamma=0.95, epsilon=0.1):
        self.grid_world = grid_world
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}
        self.actions = ["up", "down", "left", "right"]

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0)

    def update_q_value(self, state, action, new_value):
        self.q_table[(state, action)] = new_value

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = [self.get_q_value(state, a) for a in self.actions]
            max_q_value = np.argmax(q_values)
            return self.actions[max_q_value]

    def learn(self, state, action, reward, next_state):
        current_q_value = self.get_q_value(state, action)
        next_q_values = [self.get_q_value(next_state, a) for a in self.actions]
        max_next_q_value = max(next_q_values)
        new_q_value = current_q_value + self.alpha * (reward + self.gamma * max_next_q_value - current_q_value)
        self.update_q_value(state, action, new_q_value)


class SarsaAgent:
    def __init__(self, grid_world, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.grid_world = grid_world
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}
        self.actions = ["up", "down", "left", "right"]

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0)

    def update_q_value(self, state, action, new_value):
        self.q_table[(state, action)] = new_value

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = [self.get_q_value(state, a) for a in self.actions]
            max_q_value = np.argmax(q_values)
            return self.actions[max_q_value]

    def learn(self, state, action, reward, next_state, next_action):
        current_q_value = self.get_q_value(state, action)
        next_q_value = self.get_q_value(next_state, next_action)
        new_q_value = current_q_value + self.alpha * (reward + self.gamma * next_q_value - current_q_value)
        self.update_q_value(state, action, new_q_value)


def train_q_learning_agent(agent, grid_world):
    steps = 0
    rewards = 0
    while not grid_world.is_game_over():
        state = grid_world.player_position
        action = agent.choose_action(state)
        reached_goal = grid_world.move_player(action)
        next_state = grid_world.player_position
        reward = 100 if reached_goal else -1
        agent.learn(state, action, reward, next_state)
        steps += 1
        rewards += reward
    return steps, rewards


def train_sarsa_agent(agent, grid_world):
    steps = 0
    rewards = 0
    state = grid_world.player_position
    action = agent.choose_action(state)
    while not grid_world.is_game_over():
        reached_goal = grid_world.move_player(action)
        next_state = grid_world.player_position
        reward = 100 if reached_goal else -1
        next_action = agent.choose_action(next_state)
        agent.learn(state, action, reward, next_state, next_action)
        state = next_state
        action = next_action
        steps += 1
        rewards += reward
    return steps, rewards


def ExperimentAgent(your_agent_class_object,
                        epsilon=0.9, epsilon_decay=0.15,
                        num_episodes=500, alpha=0.1, gamma=0.99,
                        grid_world=None):
    if grid_world is None:
        grid_world = GridWorld(10, 10,
                        wall_positions=[ (1, 1), (2, 2), (3, 3), (4, 4),
                                            (3, 2), (3, 1),
                                            (5, 5), (5,0),
                                            (6, 1), (6,2), (6,3),
                                            (8, 9), (8, 8),  (8, 7),(8, 6),
                                            (8, 5), (8, 4),(8, 3),(8, 2),],
                        goal_positions=[(9,9)])
    YourAgentClass = your_agent_class_object
    agent = YourAgentClass(grid_world, alpha=alpha,
                           gamma=gamma, epsilon=epsilon)

    steps_per_episode = []
    reward_per_episode = []
    for episode in range(num_episodes):
        grid_world.player_position = (0, 0)
        steps = 0
        rewards = 0
        if agent.__class__.__name__ == "QLearningAgent":
            steps, rewards = train_q_learning_agent(agent, grid_world)
        elif agent.__class__.__name__ == "SarsaAgent":
            steps, rewards = train_sarsa_agent(agent, grid_world)
        steps_per_episode.append(steps)
        reward_per_episode.append(rewards)

        if episode % 50 == 0:
            agent.epsilon = max(0.1, agent.epsilon - epsilon_decay)
            with open(f"learned_policy_{YourAgentClass.__name__}_episode_{episode}.pkl", "wb") as f:
                pickle.dump(agent.q_table, f)

    print(f"{YourAgentClass.__name__} trained for {num_episodes} episodes")
    return steps_per_episode, reward_per_episode


# Create figures directory
os.makedirs('figures', exist_ok=True)

# Run experiments
print("Running QLearning...")
steps_q, rewards_q = ExperimentAgent(QLearningAgent, num_episodes=500)
print("Running Sarsa...")
steps_s, rewards_s = ExperimentAgent(SarsaAgent, num_episodes=500)

# Figure 1: Steps comparison
plt.figure(figsize=(12, 4))
plt.plot(steps_q, color='blue', alpha=0.7, label='QLearningAgent')
plt.plot(steps_s, color='orange', alpha=0.7, label='SarsaAgent')
plt.xlabel('Episode')
plt.ylabel('Steps')
plt.legend()
plt.title('Total Steps per Episode')
plt.yscale('log')
plt.tight_layout()
plt.savefig('figures/lab2_steps_comparison.png', dpi=150)
plt.close()

# Figure 2: Rewards comparison
plt.figure(figsize=(12, 4))
plt.plot(rewards_q, color='blue', alpha=0.7, label='QLearningAgent')
plt.plot(rewards_s, color='orange', alpha=0.7, label='SarsaAgent')
plt.xlabel('Episode')
plt.ylabel('Cumulative Rewards')
plt.legend()
plt.title('Cumulative Rewards per Episode')
plt.yscale('log')
plt.tight_layout()
plt.savefig('figures/lab2_rewards_comparison.png', dpi=150)
plt.close()

# Figure 3: Q-table QLearning
import seaborn as sns
episode = 300
agent_name = 'QLearningAgent'
with open(f"learned_policy_{agent_name}_episode_{episode}.pkl", "rb") as f:
    q_table_q = pickle.load(f)

action_arrow = {"left":'←', "right":'→', "up":'↑', "down":'↓', }
mat = np.zeros((10, 10)) - np.inf
directions = np.zeros((10, 10), dtype=str)
for ((x, y), action), value in q_table_q.items():
    if mat[(y, x)] < value:
        mat[y, x] = value
        directions[y, x] = action_arrow[action]
mat[~np.isfinite(mat)] = 0
vmin, vmax = np.min(mat), np.max(mat)

fig, ax = plt.subplots(1, 2, figsize=(18, 7))
sns.heatmap(mat, annot=mat, fmt=".0f", cmap="vlag", ax=ax[0], annot_kws={"fontsize":12})
ax[0].set_title("QLearningAgent Q Values Table")
ax[0].collections[0].set_clim(vmin, vmax)
sns.heatmap(mat, annot=directions, fmt='', cmap="vlag", ax=ax[1], annot_kws={"fontsize":28})
ax[1].set_title("QLearningAgent Action Table")
ax[1].collections[0].set_clim(vmin, vmax)
plt.tight_layout()
plt.savefig('figures/lab2_qtable_qlearning.png', dpi=150)
plt.close()

# Figure 4: Q-table Sarsa
agent_name = 'SarsaAgent'
with open(f"learned_policy_{agent_name}_episode_{episode}.pkl", "rb") as f:
    q_table_s = pickle.load(f)

mat = np.zeros((10, 10)) - np.inf
directions = np.zeros((10, 10), dtype=str)
for ((x, y), action), value in q_table_s.items():
    if mat[(y, x)] < value:
        mat[y, x] = value
        directions[y, x] = action_arrow[action]
mat[~np.isfinite(mat)] = 0
vmin, vmax = np.min(mat), np.max(mat)

fig, ax = plt.subplots(1, 2, figsize=(18, 7))
sns.heatmap(mat, annot=mat, fmt=".0f", cmap="vlag", ax=ax[0], annot_kws={"fontsize":12})
ax[0].set_title("SarsaAgent Q Values Table")
ax[0].collections[0].set_clim(vmin, vmax)
sns.heatmap(mat, annot=directions, fmt='', cmap="vlag", ax=ax[1], annot_kws={"fontsize":28})
ax[1].set_title("SarsaAgent Action Table")
ax[1].collections[0].set_clim(vmin, vmax)
plt.tight_layout()
plt.savefig('figures/lab2_qtable_sarsa.png', dpi=150)
plt.close()

# Figure 5: Map examples
with open('datas.json', 'r') as f:
    datas = json.load(f)

colors = {
    "BLACK": (0, 0, 0),
    "WHITE": (255, 255, 255),
    "GREEN": (0, 255, 0),
    "RED": (255, 0, 0),
    "BLUE": (0, 0, 255),
    "YELLOW": (255, 255, 0),
    "GREY": (140, 140, 140),
    "BROWN": (160, 82, 45)
}
pos_colors = {4:"GREEN", 3:"BROWN", 2:"YELLOW", 1:"BLUE", 0:"WHITE" }

for map_name in ['map_1', 'map_2']:
    grid = datas[map_name]["map"]
    grid_size = len(grid)
    init_player_pos = datas[map_name]['start_place_x'], datas[map_name]['start_place_y']
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    for x in range(grid_size):
        for y in range(grid_size):
            color = colors[pos_colors[grid[x][y]]] if not (x==init_player_pos[1] and y==init_player_pos[0]) else colors["GREY"]
            ax.add_patch(plt.Rectangle((y, grid_size - x - 1), 1, 1, color=np.array(color)/255))
    ax.set_xticks(np.arange(0, grid_size, 1))
    ax.set_yticks(np.arange(0, grid_size, 1))
    ax.grid(which='both', color='k', linewidth=2)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    plt.title(f"Visualization of {map_name}")
    plt.tight_layout()
    plt.savefig(f'figures/lab2_{map_name}.png', dpi=150)
    plt.close()

# ============================================================
# LAB 3 : Deep Q-Learning
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque

class GridWorldLab3:
    def __init__(self, width, height, blocked_positions=None):
        self.width = width
        self.height = height
        self.player_position = (0, 0)
        self.goal_position = (width - 1, height - 1)
        self.blocked_positions = blocked_positions if blocked_positions else []
        self.observation_space = (2, self.height, self.width)
        self.action_space = 4
        self.actions = ["up", "down", "left", "right"]

    def make_action(self, action):
        self.move_player(self.actions[action])

    def move_player(self, direction):
        x, y = self.player_position
        if direction == "up":
            y = max(0, y - 1)
        elif direction == "down":
            y = min(self.height - 1, y + 1)
        elif direction == "left":
            x = max(0, x - 1)
        elif direction == "right":
            x = min(self.width - 1, x + 1)
        if (x, y) not in self.blocked_positions:
            self.player_position = (x, y)
        return self.player_position == self.goal_position

    def is_game_over(self):
        return self.player_position == self.goal_position

    def get_state(self):
        state = np.zeros((2, self.height, self.width))
        state[0][self.player_position] = 1
        for block_x, block_y in self.blocked_positions:
            state[1][block_x, block_y] = 1
        return state

    def get_reward(self):
        if self.is_game_over():
            return 1
        else:
            return -0.01

    def reset(self):
        self.player_position = (0, 0)


class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        self.current_episode = []
        self.neg_memory = deque(maxlen=capacity)
        self.pos_trajectory_memory = deque(maxlen=capacity)
        self.pos_memory = deque(maxlen=capacity)

    def new_episode(self):
        self.current_episode = []

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        self.current_episode.append((state, action, reward, next_state, done))
        if reward < -0.01:
            self.neg_memory.append((state, action, reward, next_state, done))
        if reward > 0.01:
            self.pos_memory.append((state, action, reward, next_state, done))

    def is_done(self):
        return self.current_episode[-1][4]

    def get_batch(self, batch_size):
        pos_trajectory_batch = random.sample(self.pos_trajectory_memory, min(len(self.pos_trajectory_memory), batch_size//3))
        pos_batch = random.sample(self.pos_memory, min(len(self.pos_memory), batch_size//3))
        batch = random.sample(self.memory, min(len(self.memory), batch_size - len(pos_trajectory_batch) - len(pos_batch)))
        batch = batch + pos_trajectory_batch + pos_batch
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = [], [], [], [], []
        for state, action, reward, next_state, done in batch:
            state_batch.append(state)
            action_batch.append(action)
            reward_batch.append(reward)
            next_state_batch.append(next_state)
            done_batch.append(done)
        return state_batch, action_batch, reward_batch, next_state_batch, done_batch

    def __len__(self):
        return len(self.memory)

    def add_episode_pos(self):
        self.pos_trajectory_memory.extend(self.current_episode)
        self.new_episode()


class DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 16, kernel_size=5, stride=1)
        self.dropout1 = nn.Dropout(p=0.5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=4, stride=1)
        self.dropout2 = nn.Dropout(p=0.5)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1)
        self.dropout3 = nn.Dropout(p=0.5)
        self.fc1 = nn.Linear(self.feature_size(input_shape), 512)
        self.dropout4 = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(512, num_actions)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.dropout1(x)
        x = F.relu(self.conv2(x))
        x = self.dropout2(x)
        x = F.relu(self.conv3(x))
        x = self.dropout3(x)
        x = F.relu(self.fc1(x.view(x.size(0), -1)))
        x = self.dropout4(x)
        return self.fc2(x)

    def feature_size(self, input_shape):
        x = self.conv1(torch.zeros(1, *input_shape))
        x = self.conv2(x)
        x = self.conv3(x)
        return x.view(1, -1).size(1)


class DQNAgent:
    def __init__(self, alpha=0.1, gamma=0.99, epsilon=0.1, dqn_model=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}
        self.dqn_model = dqn_model

    def get_q_value(self, state, action=None):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.dqn_model(state_tensor)
        if action is None:
            return q_values
        else:
            return q_values[action]

    def update_epsilon(self, epsilon_decay=0.99):
        self.epsilon *= epsilon_decay

    def get_action(self, state, action_size=4):
        if random.random() < self.epsilon:
            return random.randint(0, action_size-1)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q_values = self.dqn_model(state_tensor)
            return q_values.argmax().item()

    def learn_from_memory(self, memory_batch):
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = memory_batch
        state_tensor = torch.tensor(state_batch, dtype=torch.float32)
        action_tensor = torch.tensor(action_batch, dtype=torch.int64).unsqueeze(1)
        reward_tensor = torch.tensor(reward_batch, dtype=torch.float32).unsqueeze(1)
        next_state_tensor = torch.tensor(next_state_batch, dtype=torch.float32)
        done_tensor = torch.tensor(done_batch, dtype=torch.float32).unsqueeze(1)

        with torch.no_grad():
            self.dqn_model.eval()
            next_q_values = self.dqn_model(next_state_tensor).max(1)[0].unsqueeze(1)

        self.dqn_model.train()
        q_values = self.dqn_model(state_tensor).gather(1, action_tensor)
        expected_q_values = reward_tensor + self.gamma * next_q_values * (1 - done_tensor)
        loss = F.smooth_l1_loss(q_values, expected_q_values)

        self.optimizer.zero_grad()
        loss.mean().backward()
        self.optimizer.step()
        self.loss = loss.detach().numpy()

    def learn(self, batch_size):
        batch = self.memory.get_batch(batch_size)
        self.learn_from_memory(batch)

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def set_memory(self, memory):
        self.memory = memory

    def set_batch_size(self, batch_size):
        self.batch_size = batch_size


def ExperimentDQNAgent():
    grid_world = GridWorldLab3(10, 10, blocked_positions=[(1, 1), (2, 2), (3, 3), (4, 4), (3, 2), (3, 1), (5,0),
                                                        (5, 5), (8, 9), (8, 8), (8, 7)])
    dqn_model = DQN(grid_world.observation_space, grid_world.action_space)
    agent = DQNAgent(alpha=0.001, gamma=0.95, epsilon=0.99, dqn_model=dqn_model)
    optimizer = optim.Adam(dqn_model.parameters(), lr=0.001)
    memory = ReplayMemory(capacity=50000)
    agent.set_optimizer(optimizer)
    agent.set_memory(memory)
    agent.set_batch_size(128)

    num_episodes = 200
    batch_size = 128
    step_per_episode = []
    cumulated_reward_per_episode = []

    print("Warm up..")
    for episode in range(1000):
        grid_world.reset()
        step = 0
        while not grid_world.is_game_over() and step < 500:
            step += 1
            state = grid_world.get_state()
            agent.dqn_model.eval()
            action = agent.get_action(state)
            grid_world.make_action(action)
            next_state = grid_world.get_state()
            reward = grid_world.get_reward()
            done = grid_world.is_game_over()
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
        if reward > 0:
            agent.memory.add_episode_pos()

    print("Training..")
    for episode in range(num_episodes):
        if episode % 10 == 0:
            print("episode_", episode)
        if episode % 10 == 0:
            torch.save(agent.dqn_model.state_dict(), f'grid_world_learned_policy_dqn_{episode}.pt')
        grid_world.reset()
        cumulated_reward = 0
        step = 0
        while not grid_world.is_game_over() and step < 500:
            step += 1
            state = grid_world.get_state()
            agent.dqn_model.eval()
            action = agent.get_action(state)
            grid_world.make_action(action)
            next_state = grid_world.get_state()
            reward = grid_world.get_reward()
            done = grid_world.is_game_over()
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            cumulated_reward += reward
            agent.dqn_model.train()
            agent.learn(batch_size=batch_size)
        cumulated_reward_per_episode.append(cumulated_reward)
        step_per_episode.append(step)
        if reward > 0:
            agent.memory.add_episode_pos()
        agent.update_epsilon(0.98)

    return step_per_episode, cumulated_reward_per_episode


print("Running DQN training...")
pas_dqn, recomp_dqn = ExperimentDQNAgent()

# Figure 6: DQN cumulated reward
plt.figure(figsize=(8, 4))
plt.plot(recomp_dqn)
plt.title('Cumulated reward per episode - DQN')
plt.xlabel('Episode')
plt.ylabel('Cumulated reward')
plt.tight_layout()
plt.savefig('figures/lab3_dqn_reward.png', dpi=150)
plt.close()

# Figure 7: DQN steps
plt.figure(figsize=(8, 4))
plt.plot(pas_dqn)
plt.title('Step per episode - DQN')
plt.xlabel('Episode')
plt.ylabel('Step')
plt.tight_layout()
plt.savefig('figures/lab3_dqn_steps.png', dpi=150)
plt.close()

print("All figures generated!")
