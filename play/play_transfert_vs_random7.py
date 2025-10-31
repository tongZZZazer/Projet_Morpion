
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
# 策略识别函数：判断当前落子属于哪类策略（align / block）
def get_move_param(game, x, y, win_length, param_mapping):
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    board = game.board

    best_align = None
    best_block = None

    rows, cols = game.board_rows, game.board_cols

    def inb(i, j):
        return 0 <= i < rows and 0 <= j < cols

    def contiguous_len(i, j, dx, dy, who):
        """不含(i,j)，向正/反两个方向各自统计连续 who 的长度，并返回 (left_len,right_len)"""
        # 正方向
        r = c = 0
        step = 1
        while True:
            ni, nj = i + dx * step, j + dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                c += 1
                step += 1
            else:
                break
        # 反方向
        step = 1
        l = 0
        while True:
            ni, nj = i - dx * step, j - dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                l += 1
                step += 1
            else:
                break
        return l, c

    def next_cell_after_run(i, j, dx, dy, run_len, side):
        """side='pos' 取正向端点的下一个格子，'neg' 取反向端点的下一个格子"""
        if side == 'pos':
            ni, nj = i + dx * (run_len + 1), j + dy * (run_len + 1)
        else:
            ni, nj = i - dx * (run_len + 1), j - dy * (run_len + 1)
        return (ni, nj) if inb(ni, nj) else None

    # ------- ALIGN：要求如果 k < win_length，则两端至少有一个空位可继续延伸 -------
    for k in get_param_length(win_length):
        label_align = f"align_{k}"
        for dx, dy in directions:
            l1, r1 = contiguous_len(x, y, dx, dy, who=1)
            count = 1 + l1 + r1
            if count == k:
                pos_next = next_cell_after_run(x, y, dx, dy, r1, 'pos')
                neg_next = next_cell_after_run(x, y, dx, dy, l1, 'neg')
                pos_empty = (pos_next is not None and board[pos_next[0]][pos_next[1]] == 0)
                neg_empty = (neg_next is not None and board[neg_next[0]][neg_next[1]] == 0)
                if k == win_length or (pos_empty or neg_empty):
                    best_align = label_align
                    break
        if best_align is not None:
            break

    # ------- BLOCK：模拟“你落子前”为空；对方在该点两边的连续长度为 l2,r2 -------
    # 规则：
    # - 若 k == win_length：只要 l2 + r2 >= win_length - 1（对手这步能成 k 连），就是 block_k
    # - 若 k  < win_length：除了要求 l2 + r2 == k - 1，还要两端至少一端有空位可继续把这条线往 win_length 延伸
    for k in get_param_length(win_length):
        label_block = f"block_{k}"
        for dx, dy in directions:
            l2, r2 = contiguous_len(x, y, dx, dy, who=-1)
            total = l2 + r2  # 你落子前，对手把这步下在(x,y)可形成的连续数-1

            # 端点后的格子（用于判断可延伸性）
            pos_next = next_cell_after_run(x, y, dx, dy, r2, 'pos')
            neg_next = next_cell_after_run(x, y, dx, dy, l2, 'neg')
            pos_empty = (pos_next is not None and board[pos_next[0]][pos_next[1]] == 0)
            neg_empty = (neg_next is not None and board[neg_next[0]][neg_next[1]] == 0)

            if k == win_length:
                if total >= win_length - 1:
                    best_block = label_block
                    break
            else:
                # 只拦“正在形成 k 连”的苗头，且需要还能往 win_length 延伸
                if total == k - 1 and (pos_empty or neg_empty):
                    best_block = label_block
                    break
        if best_block is not None:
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

        print(f"\nPartie N°{game_id} ")
        print("                                                             ")
        print(f"Coups IA (numéros):      {ai_moves}")
        print(f"Coups joueur aléatoire : {random_moves}")
        print(f"Paramètres IA associés : {param_list}")
        print("                                                             ")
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