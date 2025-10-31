# play_vs_model.py

import torch
import numpy as np

import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

MODEL_PATH = "model_1000.pt"  # 最强模型
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3


def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    return model


def print_action_mapping(rows, cols):
    print("\n动作编号映射:")
    for i in range(rows):
        line = []
        for j in range(cols):
            line.append(f"{i * cols + j + 1:2d}")  # 从1开始编号
        print(" ".join(line))
    print()


def play():
    model = load_model()
    game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)

    print("你是 O，AI 是 X，AI 先手。请输入动作编号（从1开始）。")
    game.print_board()

    while not game.is_terminal():
        if game.current_player == 1:
            # AI 回合
            pi = run_mcts(game, 30, model)
            action = np.argmax(pi)
            print(f"[AI] 选择动作: {action + 1}")
        else:
            # 人类回合
            valid = game.get_flat_valid_moves()
            print_action_mapping(game.board_rows, game.board_cols)
            while True:
                try:
                    action = int(input("请输入动作编号: ")) - 1
                    if not (0 <= action < len(valid)) or valid[action] != 1:
                        raise ValueError("非法动作")
                    break
                except Exception as e:
                    print("无效输入，请重新输入。", e)

        move = (action // game.board_cols, action % game.board_cols)
        game.make_move(move)
        game.print_board()

    winner = game.check_winner()
    if winner == 1:
        print("AI 获胜！")
    elif winner == -1:
        print("你赢了！")
    else:
        print("平局！")


if __name__ == "__main__":
    play()


"""
棋盘：
 1   2   3   4  
 5   6   7   8  
 9  10  11  12

 
可能获胜的数字：

    水平线 →
    [1, 2, 3]
    [2, 3, 4]
    [5, 6, 7]
    [6, 7, 8]
    [9, 10, 11]
    [10, 11, 12]

    垂直线 ↓
    [1, 5, 9]
    [2, 6, 10]
    [3, 7, 11]
    [4, 8, 12]

    主对角线↘
    [1, 6, 11]
    [2, 7, 12]
    
    副对角线↙
    [3, 6, 9]
    [4, 7, 10]
"""