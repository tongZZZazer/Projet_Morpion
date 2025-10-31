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
import random

# 超参数
EPISODES = 50000
GAMMA = 0.99
LR = 1e-3
MAX_STEPS_PER_EPISODE = 9

model = MorpionNet()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 先手 AI 模型（预训练好的）
model_ai_first = MorpionNet()
model_ai_first.load_state_dict(torch.load("morpion_model.pt"))
model_ai_first.eval() # 固定为评估模式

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


def train():
    all_rewards = []
    total_sampling_failures = 0

    for episode in range(EPISODES):
        sampling_failures_in_this_episode = 0
        ai_player = -1  # AI 玩家为后手
        game = MorpionGame()
        game.current_player = 1 # 设置当前玩家为人类玩家
        log_probs = []
        step_count = 0

        while not game.is_terminal() and step_count < MAX_STEPS_PER_EPISODE:
            step_count += 1
            board = game.get_flat_board().astype(np.float32)
            state_tensor = torch.tensor(board).unsqueeze(0)
            valid_mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)

            # 记录当前是哪个玩家
            current_player = game.current_player 

            # 只记录 player 1 的 log_prob，player -1的动作为随机动作
            if current_player == ai_player:
                action, log_prob = choose_action(model, state_tensor, valid_mask)
                if action is None:
                    sampling_failures_in_this_episode += 1
                    total_sampling_failures += 1
                    continue
                i, j = divmod(action.item(), 3)
                if (i, j) not in game.get_valid_moves():
                    continue
                log_probs.append(log_prob)
            else:
                with torch.no_grad():
                    action, _ = choose_action(model_ai_first, state_tensor, valid_mask)
                    if action is None:
                        i, j = random.choice(game.get_valid_moves())
                    else:
                        i, j = divmod(action.item(), 3)
                        if (i, j) not in game.get_valid_moves():
                            i, j = random.choice(game.get_valid_moves())

            game.make_move((i, j))

        if len(log_probs) == 0:
            print(f"Episode {episode} skipped (no valid actions made by AI)")
            continue

        # 奖励只基于 player 1 的胜负来评估其动作
        winner = game.check_winner()
        reward = 1 if winner == ai_player else (-1 if winner == -ai_player else 0.8)
        all_rewards.append(reward)

        returns = torch.tensor([reward * (GAMMA ** t) for t in range(len(log_probs))], dtype=torch.float32)
        log_probs_tensor = torch.stack(log_probs)
        returns = returns.to(log_probs_tensor.device)

        loss = -torch.sum(log_probs_tensor * returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 500 == 0 and episode > 0:
            avg_reward = np.mean(all_rewards[-500:])
            print(f"Episode {episode}, avg_reward: {avg_reward:.3f}, loss: {loss.item():.4f}, sampling_failures: {total_sampling_failures}")
            total_sampling_failures = 0

    torch.save(model.state_dict(), "policy_reinforce_player2_aiSecond.pt")
    print("模型训练完成并保存为 policy_reinforce_player2_aiSecond.pt")

if __name__ == "__main__":
    train()
