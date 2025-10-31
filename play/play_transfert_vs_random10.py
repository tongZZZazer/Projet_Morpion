import torch
import numpy as np
import sys
import os
import random
from collections import defaultdict  # 新增：用于全局计分

# 加入项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3
NUM_GAMES = 50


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

    # ------- BLOCK -------
    for k in get_param_length(win_length):
        label_block = f"block_{k}"
        for dx, dy in directions:
            l2, r2 = contiguous_len(x, y, dx, dy, who=-1)
            total = l2 + r2  # 你落子前，对手把这步下在(x,y)可形成的连续数-1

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

# 第四种计分：反向均分传递 保证list和为1
def reverse_share_weights(L: int):
    """
    第四种计分：反向均分传递
    1) 每个位置初始权重 = 1/L
    2) 从最后一个往前处理：自己保留一半，另一半平均分给它前面的所有位置
    3) 一直传到第一个
    返回：长度为 L、元素和为 1 的权重列表
    """
    if L <= 0:
        return []
    weights = [1.0 / L] * L
    for i in range(L - 1, 0, -1):          # i = L-1, ..., 1
        keep = weights[i] / 2.0
        share = weights[i] - keep           # 另一半
        weights[i] = keep
        inc = share / i                     # 平均分给前面 i 个位置
        for j in range(i):
            weights[j] += inc
    return weights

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

    # 新增：收集所有对局的“去除none”列表，用于全局优先级计算
    all_lists_no_none = []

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

        # 去除 'none'（保留复合项，不拆分）
        param_list_no_none = [p for p in param_list if p != "none"]

        # 原始与过滤后输出
        print(f"AI 策略编号识别(原始):     {param_list}")
        print(f"AI 策略编号识别(去除none): {param_list_no_none}")

        print("最终棋盘状态：")
        game.print_board()

        # 收集用于全局优先级排序的数据
        all_lists_no_none.append(param_list_no_none)



    # ====== 全局 Priorité 排序（等权计分：每局平均分摊） ======
    # 规则：某局长度 L 中，每个 token 加分 1/L（保留复合项，不拆分）
    scores_uniform = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0:
            continue
        inc = 1.0 / L
        for token in lst:
            scores_uniform[token] += inc

    ranking_uniform = sorted(scores_uniform.items(), key=lambda x: (-x[1], x[0]))

    print("\n=== Méthode 1 : Pondération uniforme (1/L) ===")
    if not ranking_uniform:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_uniform, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.4f}")

        # 标注并列（相同得分组）
        from collections import defaultdict as _dd_uniform
        groups_uniform = _dd_uniform(list)
        for token, sc in ranking_uniform:
            key = round(sc, 9)
            groups_uniform[key].append(token)

        ties_uniform = [(k, v) for k, v in groups_uniform.items() if len(v) > 1]
        if ties_uniform:
            print("\n注：以下参数为**并列**（等权计分，相同得分）：")
            for k, tokens in sorted(ties_uniform, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # ====== 全局 Priorité 排序（第2种：反向均分传递） ======
    # 对每一局的 param 序列，先用 reverse_share_weights(L) 生成权重，
    # 再把这些权重累加到全局分数上（保留复合项，不拆分；空列表跳过）
    scores_reverse_share = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0:
            continue
        w = reverse_share_weights(L)  # 长度为 L、和为 1 的权重向量
        for token, wi in zip(lst, w):
            scores_reverse_share[token] += wi

    ranking_reverse_share = sorted(scores_reverse_share.items(), key=lambda x: (-x[1], x[0]))

    print("\n=== Méthode 2 : Partage inversé (reverse share weights) ===")
    if not ranking_reverse_share:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_reverse_share, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.6f}")

        # 标注并列（相同得分组，按 1e-9 容差聚类）
        from collections import defaultdict as _dd_rs
        groups_rs = _dd_rs(list)
        for token, sc in ranking_reverse_share:
            key = round(sc, 9)
            groups_rs[key].append(token)

        ties_rs = [(k, v) for k, v in groups_rs.items() if len(v) > 1]
        if ties_rs:
            print("\n注：以下参数为**并列**（第四种计分，相同得分）：")
            for k, tokens in sorted(ties_rs, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # ====== 全局 Priorité 排序（Borda 位置积分） ======
    # 计分规则：某局长度 L 中，第 i 位的条目得分 (L - i + 1) / L
    scores = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0:
            continue
        for i, token in enumerate(lst, start=1):
            scores[token] += (L - i + 1) / L

    # 排序：按总分从高到低；为稳定输出，次序上按 token 名称字典序
    ranking = sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    print("\n=== Méthode 3 : Méthode de Borda (classement positionnel) ===")
    if not ranking:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.4f}")

        # 标注并列（相同得分组）
        from collections import defaultdict as _dd
        groups = _dd(list)
        for token, sc in ranking:
            key = round(sc, 9)
            groups[key].append(token)

        ties = [(k, v) for k, v in groups.items() if len(v) > 1]
        if ties:
            print("\n注：以下参数为**并列**（相同得分）：")
            for k, tokens in sorted(ties, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    # ====== 全局 Priorité 排序（Borda normalisé 计分） ======
    # 思路：对每一局的序列先按 Borda 计算位置权重 ((L - i + 1)/L)，
    #      再把该局的权重归一化（除以总和 (L+1)/2） 数学方法可证明，最后累加到全局。
    #      化简为 w_i = 2*(L - i + 1) / (L*(L+1))
    scores_borda_norm = defaultdict(float)
    for lst in all_lists_no_none:
        L = len(lst)
        if L == 0:
            continue
        denom = (L + 1) / 2.0  # Borda 权重的总和
        for i, token in enumerate(lst, start=1):
            w = ((L - i + 1) / L) / denom
            # 等价写法：w = 2.0 * (L - i + 1) / (L * (L + 1))
            scores_borda_norm[token] += w

    ranking_borda_norm = sorted(scores_borda_norm.items(), key=lambda x: (-x[1], x[0]))

    print("\n=== Méthode 4 : Méthode de Borda normalisée ===")
    if not ranking_borda_norm:
        print("（无可排序的参数）")
    else:
        for idx, (token, sc) in enumerate(ranking_borda_norm, 1):
            print(f"{idx:>2}. {token:<15} | score = {sc:.6f}")

        # 标注并列（相同得分组，按 1e-9 容差聚类）
        from collections import defaultdict as _dd_bn
        groups_bn = _dd_bn(list)
        for token, sc in ranking_borda_norm:
            key = round(sc, 9)
            groups_bn[key].append(token)

        ties_bn = [(k, v) for k, v in groups_bn.items() if len(v) > 1]
        if ties_bn:
            print("\n注：以下参数为**并列**（Borda count normalisé 计分，相同得分）：")
            for k, tokens in sorted(ties_bn, key=lambda x: -x[0]):
                print(f"  score={k:.9f} -> {tokens}")

    


# -------- 启动入口 --------
if __name__ == "__main__":
    simulate_games()
