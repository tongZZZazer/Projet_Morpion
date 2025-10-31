import torch
import numpy as np
import sys
import os
import random
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 启用3D

# 加入项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3
NUM_GAMES = 15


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


# ---- 识别策略（保持你的原实现）----
def get_move_param(game, x, y, win_length, param_mapping):
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    board = game.board

    best_align = None
    best_block = None

    rows, cols = game.board_rows, game.board_cols

    def inb(i, j):
        return 0 <= i < rows and 0 <= j < cols

    def contiguous_len(i, j, dx, dy, who):
        # 不含(i,j)，向正/反两个方向各自统计连续 who 的长度，并返回 (left_len,right_len)
        r = c = 0
        step = 1
        while True:
            ni, nj = i + dx * step, j + dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                c += 1
                step += 1
            else:
                break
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
        # side='pos' 取正向端点的下一个格子，'neg' 取反向端点的下一个格子
        if side == 'pos':
            ni, nj = i + dx * (run_len + 1), j + dy * (run_len + 1)
        else:
            ni, nj = i - dx * (run_len + 1), j - dy * (run_len + 1)
        return (ni, nj) if inb(ni, nj) else None

    # ALIGN：若 k < win_length，需要至少一端可延伸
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

    # BLOCK：见你原注释
    for k in get_param_length(win_length):
        label_block = f"block_{k}"
        for dx, dy in directions:
            l2, r2 = contiguous_len(x, y, dx, dy, who=-1)
            total = l2 + r2

            pos_next = next_cell_after_run(x, y, dx, dy, r2, 'pos')
            neg_next = next_cell_after_run(x, y, dx, dy, l2, 'neg')
            pos_empty = (pos_next is not None and board[pos_next[0]][pos_next[1]] == 0)
            neg_empty = (neg_next is not None and board[neg_next[0]][neg_next[1]] == 0)

            if k == win_length:
                if total >= win_length - 1:
                    best_block = label_block
                    break
            else:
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


def serialize_board(board):
    # 将2D棋盘拍平成一维列表（行优先），元素为 {1, -1, 0}
    return [cell for row in board for cell in row]


def simulate_games():
    model = load_model()
    merged_states = {}  # state(tuple) -> set(moves)

    print(f"=== 开始模拟 {NUM_GAMES} 局 ===")
    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)

        game_states = []  # 每一步AI落子前的棋盘状态
        game_moves = []   # 对应AI下一步落子编号(1-based)

        while not game.is_terminal():
            if game.current_player == 1:
                state_before = serialize_board(game.board)

                # 计算AI落子（当前还是 argmax，如需多走法可改为概率采样）
                pi = run_mcts(game, n_simulations=30, net=model)
                action = int(np.argmax(pi))           # 0-based
                move_number = action + 1              # 1-based 展示
                move = (action // game.board_cols, action % game.board_cols)

                game_states.append(state_before)
                game_moves.append(move_number)
                game.make_move(move)

                key = tuple(state_before)
                if key not in merged_states:
                    merged_states[key] = set()
                merged_states[key].add(move_number)

            else:
                valid = game.get_flat_valid_moves()
                valid_actions = [i for i, v in enumerate(valid) if v == 1]
                action = random.choice(valid_actions)
                move = (action // game.board_cols, action % game.board_cols)
                game.make_move(move)

        # 本局打印
        print(f"\n第 {game_id} 局（仅列出AI回合）")
        for idx, (s, m) in enumerate(zip(game_states, game_moves), start=1):
            print(f"  步 {idx}: 棋盘状态 = {s}  ->  下一步AI落子编号 = {m}")
        print("最终棋盘：")
        game.print_board()

    # 去重合并结果（状态 -> moves集合）
    print("\n=== 去重后的棋盘状态与对应落子集合（AI回合） ===")
    print(f"去重后状态数：{len(merged_states)}")
    for i, (state, moves_set) in enumerate(merged_states.items(), start=1):
        moves_sorted = sorted(moves_set)
        print(f"Etat {i}: {list(state)}")
        print(f"  liste de N° IA : {moves_sorted}  (多样性={len(moves_sorted)})")

    # 第二次分组：按 moves 集合合并不同 Etat（moves 作为 key）
    print("\n=== 按相同 moves 集合合并后的结果 ===")
    grouped = {}
    for state, moves in merged_states.items():
        key = tuple(sorted(moves))  # 例如 (8,) 或 (7,10)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(state)

    for j, (moves, states) in enumerate(grouped.items(), start=1):
        print(f"\n组 {j}: moves = {list(moves)} (包含 {len(states)} 个状态)")
        for s in states:
            print(f"  Etat: {list(s)}")

    
    # === 新增：liste inverse ===
    # 1) 完整 inverse：state -> sorted list of moves
    print("\n=== liste inverse (state -> moves 列表) ===")
    inverse_full = {}  # { state(tuple) : [sorted moves] }
    for idx, (state, moves_set) in enumerate(merged_states.items(), start=1):
        moves_sorted = sorted(moves_set)
        inverse_full[state] = moves_sorted
        print(f"Etat {idx}: {list(state)}")
        print(f"  moves = {moves_sorted}")

    # 2) 只保留唯一落子的 inverse：state -> single move
    print("\n=== liste inverse (state -> move，只有唯一落子的状态) ===")
    inverse_single = {}  # { state(tuple) : move(int) }
    single_idx = 1
    for state, moves_set in merged_states.items():
        if len(moves_set) == 1:
            only_move = next(iter(moves_set))
            inverse_single[state] = only_move
            print(f"Etat {single_idx}: {list(state)} -> move {only_move}")
            single_idx += 1

    # 如需在后续使用这两个映射，可在函数外返回/保存：
    # return inverse_full, inverse_single



# -------- 启动入口 --------
if __name__ == "__main__":
    simulate_games() 

    # 也可以循环多个 move：
    # for mv in [5,6,7,8,9,10,11,12]:
    #     visualize_distribution_for_move(grouped, move_num=mv,
    #                                     rows=BOARD_SIZE[0], cols=BOARD_SIZE[1],
    #                                     triple_indices=[0, 5, 11])
