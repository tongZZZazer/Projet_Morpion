import torch
import numpy as np
import sys
import os
import random
from collections import defaultdict  # 用于全局计分

# ===== 路径与导入 =====
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts
from ai.mcs_ai import monte_carlo_move   # MCS 对手

MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)      # 与模型动作空间一致（若你的pt是3x4，就保持(3,4)）
WIN_LENGTH = 3
NUM_GAMES = 50

# 可调参数
MCTS_SIMULATIONS = 30     # 每步MCTS仿真次数
MCS_SIMULATIONS = 400     # 每步MCS评估每个候选动作的随机模拟次数

def get_param_length(win_length):
    return list(range(win_length, 1, -1))

def generate_param_mapping(win_length):
    mapping = {}
    param_id = 1
    for k in get_param_length(win_length):
        mapping[f"param{param_id}"] = f"align_{k}"; param_id += 1
        mapping[f"param{param_id}"] = f"block_{k}"; param_id += 1
    return mapping

# ===== 修改点：加入 player_self 让识别从落子方视角进行 =====
def get_move_param(game, x, y, win_length, param_mapping, player_self=1):
    """
    player_self: 本次落子方的棋子编码（MCTS=1，MCS=-1）
    align_k: 以 player_self 的连子长度
    block_k: 阻断对手（-player_self）的连子长度
    """
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    board = game.board

    best_align = None
    best_block = None

    rows, cols = game.board_rows, game.board_cols

    def inb(i, j):
        return 0 <= i < rows and 0 <= j < cols

    def contiguous_len(i, j, dx, dy, who):
        r = c = 0
        step = 1
        while True:
            ni, nj = i + dx * step, j + dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                c += 1; step += 1
            else:
                break
        step = 1
        l = 0
        while True:
            ni, nj = i - dx * step, j - dy * step
            if inb(ni, nj) and board[ni][nj] == who:
                l += 1; step += 1
            else:
                break
        return l, c

    def next_cell_after_run(i, j, dx, dy, run_len, side):
        if side == 'pos':
            ni, nj = i + dx * (run_len + 1), j + dy * (run_len + 1)
        else:
            ni, nj = i - dx * (run_len + 1), j - dy * (run_len + 1)
        return (ni, nj) if inb(ni, nj) else None

    # ALIGN（以 player_self 为“我方”）
    for k in get_param_length(win_length):
        label_align = f"align_{k}"
        for dx, dy in directions:
            l1, r1 = contiguous_len(x, y, dx, dy, who=player_self)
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

    # BLOCK（以 -player_self 为“对手”）
    for k in get_param_length(win_length):
        label_block = f"block_{k}"
        for dx, dy in directions:
            l2, r2 = contiguous_len(x, y, dx, dy, who=-player_self)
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
        if l == best_align: matched.append(p)
        if l == best_block: matched.append(p)

    return "+".join(matched) if matched else "none"

# 反向均分传递（和为1）
def reverse_share_weights(L: int):
    if L <= 0:
        return []
    weights = [1.0 / L] * L
    for i in range(L - 1, 0, -1):
        keep = weights[i] / 2.0
        share = weights[i] - keep
        weights[i] = keep
        inc = share / i
        for j in range(i):
            weights[j] += inc
    return weights

def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    state = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model

def accumulate_priorites(all_lists_no_none, title):
    # 1) 等权计分
    scores_uniform = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0: continue
        inc = 1.0 / L
        for token in lst:
            scores_uniform[token] += inc
    ranking_uniform = sorted(scores_uniform.items(), key=lambda x: (-x[1], x[0]))
    print(f"\n=== {title} · Méthode 1 : Pondération uniforme (1/L) ===")
    if not ranking_uniform:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_uniform, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.4f}")
        from collections import defaultdict as _dd_uniform
        groups_uniform = _dd_uniform(list)
        for token, sc in ranking_uniform:
            key = round(sc, 9); groups_uniform[key].append(token)
        ties_uniform = [(k, v) for k, v in groups_uniform.items() if len(v) > 1]
        if ties_uniform:
            print("\n注：以下参数为**并列**（等权计分，相同得分）：")
            for k, tokens in sorted(ties_uniform, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # 2) 反向均分传递
    scores_reverse_share = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0: continue
        w = reverse_share_weights(L)
        for token, wi in zip(lst, w):
            scores_reverse_share[token] += wi
    ranking_reverse_share = sorted(scores_reverse_share.items(), key=lambda x: (-x[1], x[0]))
    print(f"\n=== {title} · Méthode 2 : Partage inversé (reverse share weights) ===")
    if not ranking_reverse_share:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_reverse_share, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.6f}")
        from collections import defaultdict as _dd_rs
        groups_rs = _dd_rs(list)
        for token, sc in ranking_reverse_share:
            key = round(sc, 9); groups_rs[key].append(token)
        ties_rs = [(k, v) for k, v in groups_rs.items() if len(v) > 1]
        if ties_rs:
            print("\n注：以下参数为**并列**（第四种计分，相同得分）：")
            for k, tokens in sorted(ties_rs, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # 3) Borda 位置积分
    scores_borda = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0: continue
        for i, token in enumerate(lst, start=1):
            scores_borda[token] += (L - i + 1) / L
    ranking_borda = sorted(scores_borda.items(), key=lambda x: (-x[1], x[0]))
    print(f"\n=== {title} · Méthode 3 : Méthode de Borda (classement positionnel) ===")
    if not ranking_borda:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_borda, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.4f}")
        from collections import defaultdict as _dd
        groups = _dd(list)
        for token, sc in ranking_borda:
            key = round(sc, 9); groups[key].append(token)
        ties = [(k, v) for k, v in groups.items() if len(v) > 1]
        if ties:
            print("\n注：以下参数为**并列**（相同得分）：")
            for k, tokens in sorted(ties, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # 4) Borda 正规化
    scores_borda_norm = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0: continue
        denom = (L + 1) / 2.0
        for i, token in enumerate(lst, start=1):
            w = ((L - i + 1) / L) / denom  # = 2*(L - i + 1)/(L*(L+1))
            scores_borda_norm[token] += w
    ranking_borda_norm = sorted(scores_borda_norm.items(), key=lambda x: (-x[1], x[0]))
    print(f"\n=== {title} · Méthode 4 : Méthode de Borda normalisée ===")
    if not ranking_borda_norm:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_borda_norm, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.6f}")
        from collections import defaultdict as _dd_bn
        groups_bn = _dd_bn(list)
        for token, sc in ranking_borda_norm:
            key = round(sc, 9); groups_bn[key].append(token)
        ties_bn = [(k, v) for k, v in groups_bn.items() if len(v) > 1]
        if ties_bn:
            print("\n注：以下参数为**并列**（Borda count normalisé 计分，相同得分）：")
            for k, tokens in sorted(ties_bn, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

def simulate_games_mcts_vs_mcs():
    """
    MCTS (player=1) vs MCS (player=-1)
    同时记录 MCTS 与 MCS 的策略识别，并分别计算 priorité（四种计分）。
    """
    model = load_model()
    param_mapping = generate_param_mapping(WIN_LENGTH)

    print("=== 所有策略编号定义 paramX ===")
    for key, value in param_mapping.items():
        print(f"{key}: {value}")

    # 收集：两方各自“去除 none”的策略序列
    all_lists_no_none_mcts = []
    all_lists_no_none_mcs  = []

    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
        mcts_moves = []
        mcs_moves  = []
        param_list_mcts = []
        param_list_mcs  = []

        while not game.is_terminal():
            if game.current_player == 1:
                # ---------- MCTS 落子 ----------
                pi = run_mcts(game, n_simulations=MCTS_SIMULATIONS, net=model)
                action = int(np.argmax(pi))
                mcts_moves.append(action + 1)
                move = (action // game.board_cols, action % game.board_cols)
                game.make_move(move)

                # 从 MCTS 视角识别：player_self=1
                param_str = get_move_param(game, move[0], move[1], WIN_LENGTH, param_mapping, player_self=1)
                param_list_mcts.append(param_str)

            else:
                # ---------- MCS 落子 ----------
                move = monte_carlo_move(game, num_simulations=MCS_SIMULATIONS)  # (i,j)
                mcs_moves.append(move[0] * game.board_cols + move[1] + 1)
                game.make_move(move)

                # 从 MCS 视角识别：player_self=-1
                param_str = get_move_param(game, move[0], move[1], WIN_LENGTH, param_mapping, player_self=-1)
                param_list_mcs.append(param_str)

        print(f"\n第 {game_id} 局")
        print(f"MCTS 落子编号序列: {mcts_moves}")
        print(f"MCS  落子编号序列: {mcs_moves}")

        # 去除 'none'（保留复合项，不拆分）
        mcts_no_none = [p for p in param_list_mcts if p != "none"]
        mcs_no_none  = [p for p in param_list_mcs  if p != "none"]

        print(f"MCTS 策略编号识别(原始):     {param_list_mcts}")
        print(f"MCTS 策略编号识别(去除none): {mcts_no_none}")
        print(f"MCS  策略编号识别(原始):     {param_list_mcs}")
        print(f"MCS  策略编号识别(去除none): {mcs_no_none}")

        print("最终棋盘状态：")
        game.print_board()

        all_lists_no_none_mcts.append(mcts_no_none)
        all_lists_no_none_mcs.append(mcs_no_none)

    # ====== 分别计算 priorité ======
    accumulate_priorites(all_lists_no_none_mcts, title="MCTS Priorité")
    accumulate_priorites(all_lists_no_none_mcs,  title="MCS  Priorité")

# -------- 启动入口 --------
if __name__ == "__main__":
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    simulate_games_mcts_vs_mcs()
