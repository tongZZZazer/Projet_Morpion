
import torch
import numpy as np
import sys
import os
import random

# 加入项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3
NUM_GAMES = 5


def get_param_length(win_length):
    return list(range(win_length, 1, -1))


def generate_param_mapping(win_length):
    mapping = {}
    param_id = 1
    for k in get_param_length(win_length):
        mapping[f"param{param_id}"] = f"align_{k}"
        param_id += 1
        mapping[f"param{param_id}"] = f"block_{k}"
        param_id += 1
    return mapping


# 策略识别函数：判断当前落子属于哪类策略（align / block）
def get_move_param(game, x, y, win_length, param_mapping):
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    board = game.board

    best_align = None
    best_block = None

    for k in get_param_length(win_length):
        label_align = f"align_{k}"
        label_block = f"block_{k}"

        # align_k 检查
        for dx, dy in directions:
            count = 1
            # 正方向走
            for step in range(1, k):
                nx, ny = x + dx * step, y + dy * step
                if 0 <= nx < game.board_rows and 0 <= ny < game.board_cols and board[nx][ny] == 1:
                    count += 1
                else:
                    break
            # 反方向走
            for step in range(1, k):
                nx, ny = x - dx * step, y - dy * step
                if 0 <= nx < game.board_rows and 0 <= ny < game.board_cols and board[nx][ny] == 1:
                    count += 1
                else:
                    break
            if count == k and best_align is None:
                best_align = label_align
                break

        # block_k 检查
        for dx, dy in directions:
            count = 1
            # 正方向走
            for step in range(1, k):
                nx, ny = x + dx * step, y + dy * step
                if 0 <= nx < game.board_rows and 0 <= ny < game.board_cols and board[nx][ny] == -1:
                    count += 1
                else:
                    break
            # 反方向走
            for step in range(1, k):
                nx, ny = x - dx * step, y - dy * step
                if 0 <= nx < game.board_rows and 0 <= ny < game.board_cols and board[nx][ny] == -1:
                    count += 1
                else:
                    break
            if count == k and best_block is None:
                best_block = label_block
                break

    matched = []
    for p, l in param_mapping.items():
        if l == best_align:
            matched.append(p)
        if l == best_block:
            matched.append(p)

    return "+".join(matched) if matched else "none"


def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    return model


def simulate_games():
    model = load_model()
    param_mapping = generate_param_mapping(WIN_LENGTH)

    print("=== 所有策略编号定义 paramX ===")
    for key, value in param_mapping.items():
        print(f"{key}: {value}")

    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
        ai_moves = []
        random_moves = []
        param_list = []

        while not game.is_terminal():
            if game.current_player == 1:
                pi = run_mcts(game, n_simulations=30, net=model)
                action = np.argmax(pi)
                ai_moves.append(action + 1)
                move = (action // game.board_cols, action % game.board_cols)
                game.make_move(move)
                param_str = get_move_param(game, move[0], move[1], WIN_LENGTH, param_mapping)
                param_list.append(param_str)
            else:
                valid = game.get_flat_valid_moves()
                valid_actions = [i for i, v in enumerate(valid) if v == 1]
                action = random.choice(valid_actions)
                random_moves.append(action + 1)
                move = (action // game.board_cols, action % game.board_cols)
                game.make_move(move)

        print(f"\n第 {game_id} 局")
        print(f"AI 落子编号序列:     {ai_moves}")
        print(f"随机玩家落子编号序列: {random_moves}")
        print(f"AI 策略编号识别:      {param_list}")
        print("最终棋盘状态：")
        game.print_board()




# -------- 启动入口 --------
if __name__ == "__main__":
    simulate_games()





"""
    param1: align_3
    param2: block_3
    param3: align_2
    param4: block_2

    第 1 局
    AI 落子编号序列:     [5, 8, 10, 4]
    随机玩家落子编号序列: [2, 6, 3, 9]
    AI 策略编号识别:      ['none', 'none', 'param2+param3', 'param2+param3']
    最终棋盘状态：
    . O O X
    X O . X
    O X . .
"""