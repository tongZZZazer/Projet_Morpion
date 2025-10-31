import numpy as np
import torch
import torch.nn as nn
# PyTorch 的激活函数、loss 等函数接口
import torch.nn.functional as F
import random
from game.morpion import MorpionGame
from ai.mcs_ai import monte_carlo_move

"""
    这是一个 3 层的全连接网络 9→64→64→9 
    输出对每个动作的 log 概率
    ReLu激活函数 ReLU(x)=max(0,x) 作用是将负数变为0 正数不变
    SoftMax 激活函数将输出转化为概率分布 Softmax(x_i) = exp(x_i) / sum(exp(x_j))

    模型是根据生成的数据训练20次后的结果
"""
# 1. 神经网络模型定义：MorpionNet（输入9格，输出9格动作概率）
class MorpionNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义第一个全连接层（fully connected layer）fc1
        # 输入大小为 9, 输出大小为 64，即输出一个 64 维的特征向量
        """
            输入向量是通过 线性变换 y = Wx + b 变成更高维的向量
            w 值和 b 值（权重和偏置）不是我们自己规定的，而是通过“训练”自动学出来的
            模型一开始会自动随机初始化所有权重 W 和偏置 b
            训练的过程就是不断调整 w 和 b 的值，使得模型的输出越来越接近真实值。
            如果想的话 可以将 w 和 b 的值打印出来 看训练的过程
        """
        self.fc1 = nn.Linear(9, 64)
        # 定义第二个全连接层（fully connected layer）fc2
        # 输入是第一层的输出（64维）输出还是64维
        self.fc2 = nn.Linear(64, 64)
        # 定义输出层 out, 输出是 9个数，每个代表一个格子的“动作得分”
        self.out = nn.Linear(64, 9)

    # 定义模型的前向传播函数，接收一个棋盘状态向量，经过神经网络处理，输出每个格子的 log 概率，表示落子倾向。
    # x 一组棋盘状态组成的张量，在此代码中X是一个 大小为 1000 × 9 的数组。
    def forward(self, x):
        """
            典型的全连接做法
        """
        # layer1
        x = F.relu(self.fc1(x))
        # layer2
        x = F.relu(self.fc2(x))
        """
            残差连接做法 skip connection/ResNet结构
            梯度可以“跨层传播” 防止消失
            即便层数增加 也不会退化
        """
        # # 第一层线性 + ReLU
        # res = F.relu(self.fc1(x))
        # # 第二层线性 + 残差加法 + ReLU
        # x = F.relu(self.fc2(res) + res)
        # 最终输出是一个 [batch_size, 9] 的张量，表示每个格子作为落子选择的 对数概率。
        # dim=1 表示：对每一个样本的 9 个格子“横向”做 softmax，生成一组落子概率。
        return F.log_softmax(self.out(x), dim=1)  

    """
        模拟 n 局 MCS 自我对弈，对每步保存状态和动作（用作监督学习的训练集）
    """
# 2. 数据生成器：模拟对弈生成训练数据（监督标签由 MCS 给出）
def generate_training_data(n_samples=1000):
    # X：棋盘状态，y：最佳动作索引（one-hot 编码位置）
    X, y = [], []
    for _ in range(n_samples):
        game = MorpionGame()
        while not game.is_terminal():
            # 取当前的棋盘状态 game.board 并 flatten 成 9维向量。
            # 当前玩家视角归一化（让AI只学自己）
            """
                乘完之后，当前玩家的棋子永远被表示为 +1
                对手的棋子永远被表示为 -1 空位是 0
            """
            board = game.board.flatten() * game.current_player
            # 用 MCS 给出“聪明的落子”
            move = monte_carlo_move(game.clone(), num_simulations=100)
            # 把二维坐标 (i, j) 转换为一维索引：
            move_idx = move[0] * 3 + move[1]
            # 把当前棋盘状态（9维向量）作为输入样本保存到 X 中
            X.append(board.astype(np.float32))
            # 把 MCS 给出的最佳动作索引（0~8）作为监督标签保存到 y 中
            y.append(move_idx)
            game.make_move(move)
    return np.array(X), np.array(y)

"""
    用 NLLLoss + Adam 训练优化网络，让神经网络模仿 MCS 生成动作
"""
# 3. 模型训练器：使用 NLLLoss + Adam 优化网络
def train_model():
    # X: 棋盘状态向量（形状：[样本数, 9]）
    # y: 对应每一步的动作索引（值从 0 到 8）
    X, y = generate_training_data()
    # 把 NumPy 数组转为 PyTorch 的张量（tensor）
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    model = MorpionNet()
    # Adam 优化器 : 它会在训练过程中根据反向传播自动更新模型的参数（W 和 b）
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # 定义 损失函数，配合 log_softmax 输出使用
    loss_fn = nn.NLLLoss()

    # 训练共进行 20 个 epoch（完整遍历一次数据集算一轮）
    # 每轮都会使用全体样本做一次预测 + 更新参数
    for epoch in range(20):
        # 设置模型为“训练模式”
        model.train()
        # 输入 X_tensor 到模型中，进行前向传播
        pred = model(X_tensor)
        # 用 log 概率和真实标签计算损失 表示模型预测与“正确落子位置”的差距
        loss = loss_fn(pred, y_tensor)
        # 清除旧的梯度（否则会累加）
        optimizer.zero_grad()
        # 自动执行反向传播 计算每个参数对 loss 的导数
        loss.backward()
        # 根据梯度自动更新模型参数 （W 和 b）
        optimizer.step()
        # 显示当前训练轮数和损失（越小越好）
        print(f"Epoch {epoch}, loss = {loss.item():.4f}")
    
    return model  # 返回训练好的模型

"""
    让训练好的神经网络模型 在实际对局中进行一次落子预测
"""
# 4. 模型预测器：神经网络给出下一步落子（AI 落子）
def predict_move(model, game: MorpionGame):
    # 归一化为“当前玩家视角” (保证当前玩家始终是 +1，对手是 -1) + 变成神经网络输入
    board = (game.board * game.current_player).flatten()
    # 把 board 转成 PyTorch 张量 并增加一个维度 → [1, 9]
    x_tensor = torch.tensor(board, dtype=torch.float32).unsqueeze(0)
    # 设置模型为 评估模式
    model.eval()
    # 用with来表示“进入一个不记录梯度的环境”（节省内存）
    with torch.no_grad():
        # 每个格子对应的 log 概率（或动作分数）
        logits = model(x_tensor).squeeze().numpy()

    # 得到当前棋盘上所有可落子的位置（flatten 格式）
    # 例如：[0, 1, 0, 0, 1, 0, 0, 0, 1]
    mask = game.get_flat_valid_moves()
    # 把不能下的位置的分数直接设为 -∞，防止被选
    logits = np.where(mask, logits, -np.inf)
    """
    上一行代码中的where等同于如下代码：
        for i in range(9):
            if mask[i]:                
                logits[i] = logits[i] 
            else:                      
                logits[i] = -np.inf    
    """
    # 选出最高分的格子作为落子位置（AI 的落子）
    move_idx = int(np.argmax(logits))
    return move_idx // 3, move_idx % 3
