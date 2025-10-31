import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaZeroNet(nn.Module):
    def __init__(self, board_size=(3,3), action_dim=9):
        super().__init__()
        self.rows, self.cols = board_size
        self.action_dim = action_dim  #✅ 输出动作数

        # --------- 共享特征网络 (很简洁版) ---------
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.fc = nn.Linear(64 * self.rows * self.cols, 128)

        # --------- Policy Head ---------
        self.policy_head = nn.Linear(128, action_dim)  # ✅ 不再写死 12 或 9

        # --------- Value Head ---------
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        # x shape: [B, 1, rows, cols]

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        x = x.view(x.size(0), -1)  # flatten

        x = F.relu(self.fc(x))

        policy_logits = self.policy_head(x)
        value = torch.tanh(self.value_head(x))

        return policy_logits, value
