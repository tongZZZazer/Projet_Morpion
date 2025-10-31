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

"""
    使用鲁棒改进版 REINFORCE 算法训练策略网络（含完整日志输出）
"""

# 超参数
# 训练的总局数
EPISODES = 20000
# 折扣因子，越接近 1 越重视未来奖励。
GAMMA = 0.99
# 学习率
# 1e-3 是一个常用的初始值，通常在训练过程中会进行调整。
LR = 1e-3
# 每局最多步数 避免死循环
MAX_STEPS_PER_EPISODE = 9

# 创建一个策略神经网络 使用 Adam 优化器对网络参数进行更新
model = MorpionNet()
optimizer = optim.Adam(model.parameters(), lr=LR)

"""
    这是一个选择动作的函数，它会根据当前状态和有效掩码来选择一个动作。
    state: 当前局面，形状为 [1, 9] 表示棋盘一维化的张量
    valid_mask: 同样形状为 [1, 9]，每个位置是 1 表示合法落子 0 表示非法（格子已占）
    MAX_STEPS_PER_EPISODE: 限制一局游戏最多可以进行多少步（防止整局死循环）
    max_attempts: 限制每次采样动作时，最多尝试多少次以获得一个合法动作（防止某一步卡住）
"""
def choose_action(state, valid_mask, max_attempts=5):
    for _ in range(max_attempts):
        # 将当前棋盘状态 state 输入策略神经网络 model，得到每个可能动作（9个格子）的原始打分 logits
        logits = model(state)
        # 用合法动作掩码 valid_mask 对神经网络输出的 logits 做处理，把非法格子的打分降低到极小值，防止后面 softmax 时被选中。
        # valid_mask 例子 [1, 0, 0, 1, 1, 0, 1, 1, 1] 9格棋盘中，格子 1, 2, 5 非法
        logits = logits + torch.log(valid_mask + 1e-10) # 1e-10 = 0.0000000001
        # 将网络输出的 logits 转换成一个 概率分布，每个动作（格子）都有一个概率，总和为 1，用于表示策略网络“下一步下在哪”的倾向
        probs = F.softmax(logits, dim=-1)

        # 做 数值稳定性检查，防止网络输出的动作概率出现“错误”或“无意义”的情况。如果发现有 NaN 或者全为 0 的概率分布，就跳过本次动作选择，重新尝试
        if torch.isnan(probs).any() or torch.all(probs == 0):
            # 如果出错，跳过这次采样，重新尝试
            continue

        # 创建一个离散型概率分布对象 dist，它可以根据策略概率 probs，来随机采样一个动作（action），并计算该动作对应的对数概率 log_prob
        dist = torch.distributions.Categorical(probs)
        # 从概率分布中采样一个动作 action 按概率采样(概率大的动作被抽中的机会更大 但概率小的动作仍然有机会被探索 → 这正是强化学习想要的“探索 vs 利用”权衡)
        action = dist.sample()
        # 计算 log 概率
        log_prob = dist.log_prob(action)
        return action, log_prob
    return None, None

def train():
    all_rewards = []
    total_sampling_failures = 0


    for episode in range(EPISODES):
        sampling_failures_in_this_episode = 0
        game = MorpionGame()
        log_probs = []
        reward = 0
        step_count = 0

        while not game.is_terminal() and step_count < MAX_STEPS_PER_EPISODE:
            step_count += 1
            board = game.get_flat_board().astype(np.float32)
            state_tensor = torch.tensor(board).unsqueeze(0)
            valid_mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)

            action, log_prob = choose_action(state_tensor, valid_mask)
            if action is None:
                sampling_failures_in_this_episode += 1
                total_sampling_failures += 1
                continue

            # 返回商和余数
            i, j = divmod(action.item(), 3)
            if (i, j) not in game.get_valid_moves():
                continue

            game.make_move((i, j))
            log_probs.append(log_prob)

        if len(log_probs) == 0:
            print(f"Episode {episode} skipped (no valid actions made)")
            continue

        winner = game.check_winner()
        reward = 1 if winner == 1 else (-1 if winner == -1 else 0)
        all_rewards.append(reward)

        # 计算每一步的 “折扣回报（discounted return）
        returns = torch.tensor([reward * (GAMMA ** t) for t in range(len(log_probs))], dtype=torch.float32)
        log_probs_tensor = torch.stack(log_probs)
        # 保证 returns 和 log_probs_tensor 在同一个计算设备上（CPU），避免出错
        returns = returns.to(log_probs_tensor.device)

        loss = -torch.sum(log_probs_tensor * returns)

        # 清空之前的梯度缓存，避免梯度累加污染
        optimizer.zero_grad()
        # 反向传播：根据当前 loss 值计算每个参数的梯度
        loss.backward()
        # 使用优化器更新神经网络的参数（模型学习了）
        optimizer.step()

        if episode % 500 == 0 and episode > 0:
            avg_reward = np.mean(all_rewards[-500:])
            print(f"Episode {episode}, avg_reward: {avg_reward:.3f}, loss: {loss.item():.4f}, sampling_failures: {total_sampling_failures}")
            # 重置计数器
            total_sampling_failures = 0  
    torch.save(model.state_dict(), "policy_reinforce.pt")
    print("模型训练完成并保存为 policy_reinforce.pt")

if __name__ == "__main__":
    train()