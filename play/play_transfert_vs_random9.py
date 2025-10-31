import torch
import numpy as np
import sys
import os
import random

# 加入项目根目录（确保能 import 到你的 game/ 与 train/ 包）
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

# ===== 配置 =====
MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)     # 行, 列
WIN_LENGTH = 3
NUM_GAMES = 15


# ===== 策略映射工具 =====
def get_param_length(win_length: int):
    # 例如 win_length=3 -> [3, 2]
    return list(range(win_length, 1, -1))

def generate_param_mapping(win_length: int):
    """
    生成形如：
      param1: align_3
      param2: block_3
      param3: align_2
      param4: block_2
    的映射，便于把识别到的策略名映射回 paramX。
    """
    mapping = {}
    param_id = 1
    for k in get_param_length(win_length):
        mapping[f"param{param_id}"] = f"align_{k}"; param_id += 1
        mapping[f"param{param_id}"] = f"block_{k}"; param_id += 1
    return mapping


# ===== 识别某一步的策略（align_k / block_k -> paramX） =====
def get_move_param(game: MorpionGame, x: int, y: int, win_length: int, param_mapping: dict):
    """
    约定：在该函数调用时，(x,y) 这一步已经**落下**在棋盘上（即 board[x][y] == 1）。
    返回：'paramX+paramY' 或 'none'
    """
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    board = game.board

    best_align = None
    best_block = None

    rows, cols = game.board_rows, game.board_cols

    def inb(i, j):
        return 0 <= i < rows and 0 <= j < cols

    def contiguous_len(i, j, dx, dy, who):
        """不含(i,j)，向正/反两个方向各自统计连续 who 的长度，并返回 (left_len, right_len)"""
        # 正向
        r = 0
        step = 1
        while True:
            ni, nj = i + dx * step, j + dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                r += 1
                step += 1
            else:
                break
        # 反向
        l = 0
        step = 1
        while True:
            ni, nj = i - dx * step, j - dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                l += 1
                step += 1
            else:
                break
        return l, r

    def next_cell_after_run(i, j, dx, dy, run_len, side):
        """取到端点后的下一个格子坐标，用于判断“可延伸性”"""
        if side == 'pos':
            ni, nj = i + dx * (run_len + 1), j + dy * (run_len + 1)
        else:
            ni, nj = i - dx * (run_len + 1), j - dy * (run_len + 1)
        return (ni, nj) if inb(ni, nj) else None

    # --- ALIGN：如果 k < win_length，需要至少一端可延伸 ---
    for k in get_param_length(win_length):
        label_align = f"align_{k}"
        found = False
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
                    found = True
                    break
        if found:
            break

    # --- BLOCK：若 k==win_length：只要对手两端总长 >= win_length-1 即为 block_k
    #            若 k< win_length：要求总长 == k-1 且至少一端可延伸 ---
    for k in get_param_length(win_length):
        label_block = f"block_{k}"
        found = False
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
                    found = True
                    break
            else:
                if total == k - 1 and (pos_empty or neg_empty):
                    best_block = label_block
                    found = True
                    break
        if found:
            break

    matched = []
    for p, lbl in param_mapping.items():
        if lbl == best_align:
            matched.append(p)
        if lbl == best_block:
            matched.append(p)

    return "+".join(matched) if matched else "none"


# ===== 其它工具 =====
def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    return model

def serialize_board(board_2d):
    """2D 棋盘拍平为 list（行优先），元素为 {1,-1,0}"""
    return [cell for row in board_2d for cell in row]


# ===== 主流程：模拟并打印三段信息 + 合并相同 etat（按 (action,param) 去重）=====
def simulate_games():
    model = load_model()
    param_mapping = generate_param_mapping(WIN_LENGTH)

    print("=== 参数映射（paramX -> 语义）===")
    for k, v in param_mapping.items():
        print(f"{k}: {v}")

    # 合并相同 etat 的容器：
    # state(tuple) -> {"pairs": [(action, param), ...], "seen": set((action, param), ...)}
    merged_by_state = {}

    print(f"\n=== 开始模拟 {NUM_GAMES} 局 ===")
    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
        print(f"\n----- Partie N°{game_id} -----")
        print("                                      ")

        while not game.is_terminal():
            if game.current_player == 1:
                # 1) 记录该步之前的棋盘（用于 à l'etat）
                state_before = serialize_board(game.board)
                state_key = tuple(state_before)

                # 2) 计算 AI 动作
                pi = run_mcts(game, n_simulations=30, net=model)
                action = int(np.argmax(pi))  # 0-based
                move_number = action + 1     # 1-based 展示
                move = (action // game.board_cols, action % game.board_cols)

                # 3) 执行落子，再做策略识别
                game.make_move(move)
                param_str = get_move_param(game, move[0], move[1], WIN_LENGTH, param_mapping)

                # 4) 打印三条信息
                print(f"à l'etat [{', '.join(map(str, state_before))}]")
                print(f"IA action [{move_number}]")
                print(f"pour param [{param_str}]\n")

                # 5) 合并并按 (action,param) 去重（全局去重，不仅相邻）
                rec = merged_by_state.setdefault(state_key, {"pairs": [], "seen": set()})
                pair = (move_number, param_str)
                if pair not in rec["seen"]:
                    rec["pairs"].append(pair)
                    rec["seen"].add(pair)

            else:
                # 随机对手
                valid = game.get_flat_valid_moves()
                valid_actions = [i for i, v in enumerate(valid) if v == 1]
                action = random.choice(valid_actions)
                move = (action // game.board_cols, action % game.board_cols)
                game.make_move(move)

        print("最终棋盘：")
        game.print_board()

    # ===== 赛后：合并相同 etat 的统计 =====
    print("\n=== 合并相同 etat 的统计（state -> actions list / params list；按 (action,param) 去重）===")
    print(f"去重后 etat 数量：{len(merged_by_state)}")
    for idx, (state, rec) in enumerate(merged_by_state.items(), start=1):
        actions_list = [a for (a, p) in rec["pairs"]]
        params_list  = [p for (a, p) in rec["pairs"]]
        print(f"\nEtat {idx}: [{', '.join(map(str, state))}]")
        print(f"IA action list [{', '.join(map(str, actions_list))}]")
        print(f"pour param list [{', '.join(params_list)}]")

    # 如需“只去重相邻重复”，把上面的 set 去重改成：
    #   if not rec["pairs"] or rec["pairs"][-1] != pair:
    #       rec["pairs"].append(pair)
    # 这样就只压缩连续的重复项（保留远处重复）。

    
    
    # ===== 赛后：按相同 move 分组（列出 etat 及其对应的 param）=====
    from collections import defaultdict, Counter

    # move -> { state(tuple) : set(params) }
    move_to_stateparams = defaultdict(lambda: {})

    for state, rec in merged_by_state.items():
        for action, param in rec["pairs"]:  # 已按 (action,param) 去重
            d = move_to_stateparams[action]
            if state not in d:
                d[state] = set()
            d[state].add(param)

    print("\n=== 按相同 IA action 分组：列出不同 etat 及其对应 param ===")
    for move in sorted(move_to_stateparams.keys()):
        d = move_to_stateparams[move]  # {state: set(params)}
        print(f"\nMove {move}: ({len(d)} 个 etat)")
        # 可按需要给 state 排序；这里保持插入顺序即可，若想排序可用：for state in sorted(d.keys()):
        for i, (state, params_set) in enumerate(d.items(), start=1):
            params_sorted = sorted(params_set)
            params_str = ", ".join(params_sorted) if params_sorted else "none"
            print(f"  Etat {i}: [{', '.join(map(str, state))}] -> param [{params_str}]")

        # （可选）统计该 move 下各 param 的出现次数（以 etat 为单位计数）
        # param_counter = Counter()
        # for params_set in d.values():
        #     for p in params_set:
        #         param_counter[p] += 1
        # if param_counter:
        #     stats = ", ".join([f"{k}:{v}" for k, v in param_counter.most_common()])
        #     print(f"  param 统计：{stats}")



# ===== 启动入口 =====
if __name__ == "__main__":
    simulate_games()
