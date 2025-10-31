import torch

"""
    只加载权重字典的方式
"""
# 加载了一个 PyTorch 模型的权重参数
state_dict = torch.load("policy_reinforce_player1_aiFirst.pt")
# 打印模型的参数名称和形状
for name, param in state_dict.items():
    print(name, param.shape)
print("模型已加载")

"""
    以下是输出结果：

    fc1.weight torch.Size([64, 9])
    fc1.bias torch.Size([64])
    fc2.weight torch.Size([64, 64])
    fc2.bias torch.Size([64])
    out.weight torch.Size([9, 64])
    out.bias torch.Size([9])
    模型已加载

    exemple : 
    x = [1, -1, 0, 0, 1, 0, -1, 0, 0]  
    x   → fc1.weight * x + fc1.bias  → ReLU → [64]
        → fc2.weight * x + fc2.bias  → ReLU → [64]
        → out.weight * x + out.bias  → log_softmax → [9]
"""

import os
print("当前工作目录是：", os.getcwd())
print("当前文件位置是：", os.path.abspath(__file__))


"""
    加载到模型里
"""
import sys
import os
# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai.nn_supervise import MorpionNet
model = MorpionNet()
model.load_state_dict(torch.load("policy_reinforce_player1_aiFirst.pt"))
# 遍历model.named_parameters()，打印每个参数的名称和形状
# for name, param in model.named_parameters():
#     print(name, param.data)
print(model.fc1.weight.data)