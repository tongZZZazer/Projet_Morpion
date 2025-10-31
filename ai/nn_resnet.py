"""
    神经网络模型（含残差连接）
"""

# ai/morpion_resnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义一个残差块：输入 → Linear → ReLU → 加回输入 → ReLU
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x):
        return F.relu(self.fc(x) + x)

# 主网络结构：输入 9 → 展开 → 残差块 → 输出 9 logits
class MorpionResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_in = nn.Linear(9, 64)
        self.res1 = ResidualBlock(64)
        self.res2 = ResidualBlock(64)
        self.out = nn.Linear(64, 9)

    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.res1(x)
        x = self.res2(x)
        return self.out(x)  # 输出 raw logits
