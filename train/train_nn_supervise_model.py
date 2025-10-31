# 脚本只运行一次，用来训练并保存模型。

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai.nn_supervise import train_model
import torch
"""
    训练完成后，把神经网络模型保存到文件中
"""
model = train_model()
"""
    仅保存模型权重，而不是整个模型结构
    输出=输入×权重矩阵+偏置
    神经网络中每一层计算的本质：线性变换 + 偏置 (y=W⋅x+b)
    output = w1 * x1 + w2 * x2 + b
"""
torch.save(model.state_dict(), "morpion_model.pt")  
print("模型已保存")
