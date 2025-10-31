# train/train_generalised_alpha_zero.py

import os
import random
import numpy as np
from collections import deque
from tqdm import trange, tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import sys
import os
# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from game.transfert_morpion import MorpionGame

"""
目前为止没有进行模块化处理，不太需要

    支持自我对弈self-play
    使用 MCTS 进行动作概率估计
    神经网络双头结构 (策略 π + 价值 v)
    Replay Buffer 采样训练
    训练中自动保存模型（每 100 局）

    | variable      | value                | description          
    | ------------- | -------------------- | ------------- 
    | n_games       | 1000                 | 总共训练局数        
    | n_simulations | 30                   | 每一步 MCTS 模拟次数 
    | batch_size    | 64                   | 每轮训练样本数量      
    | lr            | 1e-3                 | Adam 优化器学习率   


    当前棋盘状态 S
        ↓
    神经网络预测 π(s), v(s) : 
        π(s)表示在当前状态 s 下，每个合法动作的优先概率分布；
        v(s)表示在当前状态 s 下，对当前玩家而言的期望胜率；
        ↓
    MCTS 用 π 引导模拟、v 引导simulate
        ↓
    模拟后得到每个动作的访问次数 N(s,a) : 
        N(s, a) 表示在蒙特卡洛树搜索MCTS过程中 从状态 s 开始，执行动作 a 被访问（模拟）的次数。
        ↓
    归一化为概率 π_mcts 选 argmax(π_mcts)
        ↓
    执行该动作


"""

# ----- Neural Network -----
class AlphaZeroNet(nn.Module):
    def __init__(self, board_size, action_size):
        super().__init__()
        input_size = board_size[0] * board_size[1]
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.policy_head = nn.Linear(128, action_size)
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        policy = F.log_softmax(self.policy_head(x), dim=1)
        value = torch.tanh(self.value_head(x))
        return policy, value


# ----- MCTS Node -----
class MCTSNode:
    def __init__(self, game):
        self.game = game
        self.visits = 0
        self.value_sum = 0
        self.children = {}
        self.prior = 0

    def expanded(self):
        return len(self.children) > 0


# ----- MCTS Search -----
"""
    对当前游戏局面运行 多次模拟n_simulations 次，结合神经网络的策略与价值输出，返回一个基于访问次数的 动作概率分布 π。
"""

"""
    run_mcts():
        └─ 初始化根节点
        └─ 为根节点扩展所有合法子节点 (用策略网络policy network)
        └─ for n 次：
            └─ simulate(root)
"""

def run_mcts(game, n_simulations, net, cpuct=1.0):
    """
        cpuct控制探索与利用的权衡 
        score = Q + U
        Q : 这个动作的当前平均价值 利用 exploitation
        U : 鼓励探索不太被访问的节点 exploration
    """
    root = MCTSNode(game.clone())
    policy, _ = net(torch.tensor([game.get_flat_board()], dtype=torch.float32))
    valid = game.get_flat_valid_moves()
    probs = torch.exp(policy)[0].detach().numpy() * valid
    probs /= np.sum(probs)
    for a in range(game.get_action_size()):
        if valid[a] == 1:
            child = game.clone()
            child.make_move((a // game.board_cols, a % game.board_cols))
            node = MCTSNode(child)
            node.prior = probs[a]
            root.children[a] = node

    for _ in range(n_simulations):
        simulate(root, net, cpuct)

    visits = np.array([root.children[a].visits if a in root.children else 0 for a in range(game.get_action_size())])
    if np.sum(visits) == 0:
        visits += valid
    probs = visits / np.sum(visits)
    return probs

"""
    simulate(node):
        └─ 如果是终局 → 返回 reward
        └─ 如果未展开 → 用网络展开，返回 value
        └─ 如果已展开 → 选择最优子节点并递归 simulate(child)
        └─ 更新 child.visits / value_sum
        └─ 返回 -v (用于反向传播)
"""

def simulate(node, net, cpuct):
    if node.game.is_terminal():
        reward = node.game.get_reward()
        return reward

    if not node.expanded():
        policy, value = net(torch.tensor([node.game.get_flat_board()], dtype=torch.float32))
        valid = node.game.get_flat_valid_moves()
        probs = torch.exp(policy)[0].detach().numpy() * valid
        probs /= np.sum(probs)
        for a in range(node.game.get_action_size()):
            if valid[a] == 1:
                child = node.game.clone()
                child.make_move((a // node.game.board_cols, a % node.game.board_cols))
                child_node = MCTSNode(child)
                child_node.prior = probs[a]
                node.children[a] = child_node
        return value.item()

    total_visits = sum(child.visits for child in node.children.values())
    best_score, best_action = -float('inf'), -1
    for a, child in node.children.items():
        u = cpuct * child.prior * (np.sqrt(total_visits + 1) / (1 + child.visits))
        q = child.value_sum / (1 + child.visits)
        score = q + u
        if score > best_score:
            best_score, best_action = score, a

    v = simulate(node.children[best_action], net, cpuct)
    child = node.children[best_action]
    child.visits += 1
    child.value_sum += v
    return -v


# ----- Training Loop -----
def train():
    game = MorpionGame()
    net = AlphaZeroNet((game.board_rows, game.board_cols), game.get_action_size())
    optimizer = optim.Adam(net.parameters(), lr=1e-3)

    replay_buffer = deque(maxlen=10000)
    batch_size = 64
    n_games = 1000
    n_simulations = 30

    for g in trange(n_games):
        states, pis, players = [], [], []
        current_game = MorpionGame()

        while not current_game.is_terminal():
            pi = run_mcts(current_game, n_simulations, net)
            action = np.random.choice(len(pi), p=pi)
            states.append(current_game.get_flat_board())
            pis.append(pi)
            players.append(current_game.current_player)
            current_game.make_move((action // current_game.board_cols, action % current_game.board_cols))

        reward = current_game.get_reward()
        for s, p, player in zip(states, pis, players):
            replay_buffer.append((s, p, reward if player == current_game.current_player * -1 else -reward))

        if len(replay_buffer) >= batch_size:
            minibatch = random.sample(replay_buffer, batch_size)
            state_tensor = torch.tensor([s for s, _, _ in minibatch], dtype=torch.float32)
            pi_tensor = torch.tensor([p for _, p, _ in minibatch], dtype=torch.float32)
            v_tensor = torch.tensor([[v] for _, _, v in minibatch], dtype=torch.float32)

            out_pi, out_v = net(state_tensor)
            loss_pi = -torch.mean(torch.sum(pi_tensor * out_pi, dim=1))
            loss_v = F.mse_loss(out_v, v_tensor)
            loss = loss_pi + loss_v

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (g + 1) % 100 == 0:
            torch.save(net.state_dict(), f"model_{g+1}.pt")
            tqdm.write(f"[INFO] Saved model at game {g + 1}")


if __name__ == "__main__":
    os.makedirs("train", exist_ok=True)
    train()
