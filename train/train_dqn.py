import torch
import torch.nn.functional as F
import random
import numpy as np
from collections import deque

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.dqn_ai import DQN, DQNAgent

# --- 初始化网络和参数 ---
model = DQN()
target_model = DQN()
target_model.load_state_dict(model.state_dict())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

buffer = deque(maxlen=10000)
gamma = 0.99
batch_size = 64
episodes = 3000
epsilon = 1.0
epsilon_min = 0.05
tau = 0.01  # soft update ratio

wins = draws = losses = 0

def get_opponent():
    if random.random() < 0.3:
        return DQNAgent(None, epsilon=1.0)  # 随机玩家
    else:
        return DQNAgent(target_model, epsilon=0.0)  # 固定策略

for episode in range(1, episodes + 1):
    game = MorpionGame()
    agent1 = DQNAgent(model, epsilon)  # 当前训练模型
    agent2 = get_opponent()

    # --- 控制AI先手或后手 ---
    if episode % 2 == 0:
        game.current_player = 1
        is_ai_turn = lambda p: p == 1
    else:
        game.current_player = -1
        is_ai_turn = lambda p: p == -1

    state = game.get_canonical_form().flatten().astype(np.float32)
    done = False

    while not done:
        valid_actions = [i * 3 + j for i, j in game.get_valid_moves()]

        if is_ai_turn(game.current_player):
            action = agent1.select_action(state, valid_actions)
        else:
            action = agent2.select_action(state, valid_actions)

        i, j = divmod(action, 3)
        game.make_move((i, j))
        next_state = game.get_canonical_form().flatten().astype(np.float32)

        done = game.is_terminal()
        reward = game.get_reward()

        if is_ai_turn(-game.current_player):  # AI刚才下完
            buffer.append((state, action, reward, next_state, done))

        state = next_state

        # 统计胜负
        if done:
            winner = game.check_winner()
            if winner == 1:
                wins += 1
            elif winner == -1:
                losses += 1
            else:
                draws += 1

    # --- Double DQN 训练 ---
    if len(buffer) >= batch_size:
        batch = random.sample(buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.BoolTensor(dones)

        q_values = model(states).gather(1, actions).squeeze()

        next_actions = model(next_states).argmax(1, keepdim=True)
        next_q_values = target_model(next_states).gather(1, next_actions).squeeze()
        targets = rewards + gamma * next_q_values * (~dones)

        loss = F.mse_loss(q_values, targets.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        for param, target_param in zip(model.parameters(), target_model.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    # --- 衰减探索率 ---
    if episode < 5000:
        epsilon = max(epsilon_min, epsilon * 0.995)
    elif episode < 10000:
        epsilon = max(epsilon_min, epsilon * 0.999)
    else:
        epsilon = max(epsilon_min, epsilon * 0.9995)

    # --- 打印统计信息 ---
    if episode % 100 == 0:
        print(f"[Ep {episode}] Win: {wins}, Draw: {draws}, Loss: {losses}, Epsilon: {epsilon:.3f}")
        wins = draws = losses = 0

# --- 保存模型 ---
torch.save(model.state_dict(), "dqn_model.pt")
print("Training finished. Model saved.")