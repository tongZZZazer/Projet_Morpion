import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

class DQN(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=128, output_dim=9):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, model, epsilon=1.0):
        self.model = model
        self.epsilon = epsilon

    def select_action(self, state, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        with torch.no_grad():
            q_values = self.model(torch.FloatTensor(state).unsqueeze(0)).squeeze(0)
            q_values[[i for i in range(9) if i not in valid_actions]] = -float('inf')
            return torch.argmax(q_values).item()
