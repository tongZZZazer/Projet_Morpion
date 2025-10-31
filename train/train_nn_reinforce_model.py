import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.nn_supervise import MorpionNet

# 超参数
EPISODES = 20000
GAMMA = 0.99
LR = 1e-3
MAX_STEPS_PER_EPISODE = 9

# 两个策略模型分别控制 player 1 和 player -1
model_1 = MorpionNet()
model_2 = MorpionNet()
optimizer_1 = optim.Adam(model_1.parameters(), lr=LR)
optimizer_2 = optim.Adam(model_2.parameters(), lr=LR)

# 根据当前模型选择动作
def choose_action(model, state, valid_mask, max_attempts=5):
    for _ in range(max_attempts):
        logits = model(state)
        logits = logits + torch.log(valid_mask + 1e-10)
        probs = F.softmax(logits, dim=-1)
        if torch.isnan(probs).any() or torch.all(probs == 0):
            continue
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob
    return None, None

# 训练循环
def train():
    all_rewards = []
    total_sampling_failures = 0

    for episode in range(EPISODES):
        sampling_failures_in_this_episode = 0
        game = MorpionGame()
        log_probs_1, log_probs_2 = [], []
        step_count = 0

        while not game.is_terminal() and step_count < MAX_STEPS_PER_EPISODE:
            step_count += 1
            board = game.get_flat_board().astype(np.float32)
            state_tensor = torch.tensor(board).unsqueeze(0)
            valid_mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)

            current_player = game.current_player
            model = model_1 if current_player == 1 else model_2
            action, log_prob = choose_action(model, state_tensor, valid_mask)

            if action is None:
                sampling_failures_in_this_episode += 1
                total_sampling_failures += 1
                continue

            i, j = divmod(action.item(), 3)
            if (i, j) not in game.get_valid_moves():
                continue

            if current_player == 1:
                log_probs_1.append(log_prob)
            else:
                log_probs_2.append(log_prob)

            game.make_move((i, j))

        winner = game.check_winner()
        reward_1 = 1 if winner == 1 else (-1 if winner == -1 else 0)
        reward_2 = -reward_1  # 对手奖励相反
        all_rewards.append(reward_1)

        def update_model(log_probs, reward, model, optimizer):
            if len(log_probs) == 0:
                return 0.0
            returns = torch.tensor([reward * (GAMMA ** t) for t in range(len(log_probs))], dtype=torch.float32)
            log_probs_tensor = torch.stack(log_probs)
            # 将 returns 张量移动到与 log_probs_tensor 相同的设备（CPU），以确保后续计算不会报错
            returns = returns.to(log_probs_tensor.device)
            loss = -torch.sum(log_probs_tensor * returns)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return loss.item()

        loss1 = update_model(log_probs_1, reward_1, model_1, optimizer_1)
        loss2 = update_model(log_probs_2, reward_2, model_2, optimizer_2)

        if episode % 500 == 0 and episode > 0:
            avg_reward = np.mean(all_rewards[-500:])
            print(f"Episode {episode}, avg_reward: {avg_reward:.3f}, loss1: {loss1:.4f}, loss2: {loss2:.4f}, sampling_failures: {total_sampling_failures}")
            total_sampling_failures = 0

    torch.save(model_1.state_dict(), "policy_player1.pt")
    torch.save(model_2.state_dict(), "policy_player2.pt")
    print("模型训练完成并保存为 policy_player1.pt 和 policy_player2.pt")

if __name__ == "__main__":
    train()
