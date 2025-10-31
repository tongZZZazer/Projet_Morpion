from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import numpy as np

"""
    只关注最后结果 不在乎中间的每步都做了什么
    进行10轮对战 双方都用aifirst模型 效果不好 基本上每局的棋盘落子都是相同的
"""

# ────────────────────────────────────────────────────────────────
# 1.  解析项目根目录路径，从而导入已有的模块
# ────────────────────────────────────────────────────────────────
PROJ_ROOT = Path(__file__).resolve().parent.parent  # «projet_morpion»
sys.path.append(str(PROJ_ROOT))

from game.morpion import MorpionGame               # pylint: disable=wrong-import-position
from ai.nn_supervise import MorpionNet             # pylint: disable=wrong-import-position

# ────────────────────────────────────────────────────────────────
# 2.  工具函数：动态生成 n×n 棋盘上所有可能的胜利线路（3 连线、4 连线等）
# ────────────────────────────────────────────────────────────────

"""
if n = 3, then the winning lines are:
    [
    [0, 1, 2],   # 第 1 行
    [3, 4, 5],   # 第 2 行
    [6, 7, 8],   # 第 3 行
    [0, 3, 6],   # 第 1 列
    [1, 4, 7],   # 第 2 列
    [2, 5, 8],   # 第 3 列
    [0, 4, 8],   # 主对角线
    [2, 4, 6],   # 副对角线
    ]
"""
def gen_win_lines(n: int) -> List[List[int]]:
    lines = []
    for r in range(n): lines.append([r * n + c for c in range(n)]) # r = range
    for c in range(n): lines.append([r * n + c for r in range(n)]) # c = column
    lines.append([i * n + i for i in range(n)])
    lines.append([i * n + (n - 1 - i) for i in range(n)])
    return lines

# ────────────────────────────────────────────────────────────────
# 3.  Check winner
# ────────────────────────────────────────────────────────────────

def check_win_flat(flat: np.ndarray, n: int, player: int) -> bool:
    target = n * player
    for line in gen_win_lines(n):
        if flat[line].sum() == target:
            return True
    return False

# ────────────────────────────────────────────────────────────────
# 4.  显示棋盘内容
# ────────────────────────────────────────────────────────────────

def board_to_str(board: np.ndarray) -> str:
    symbols = {1: "X", -1: "O", 0: "."}
    rows = ["  " + " ".join("123"[: board.shape[1]])]
    for i, row in enumerate(board):
        rows.append(str(i + 1) + " " + " ".join(symbols[cell] for cell in row))
    return "\n".join(rows)

def print_board(board: np.ndarray):
    print(board_to_str(board))
    print()

# ────────────────────────────────────────────────────────────────
# 5.  ai move: 使用神经网络模型预测落子位置
# ────────────────────────────────────────────────────────────────

def ai_move(game: MorpionGame, model: MorpionNet) -> Tuple[int, int]:
    flat = torch.tensor(game.get_flat_board(), dtype=torch.float32).unsqueeze(0)
    mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)
    with torch.no_grad():
        logits = model(flat) + torch.log(mask + 1e-10)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    if np.isnan(probs).any() or np.allclose(probs, 0):
        idx = np.random.choice(np.where(mask.squeeze(0).numpy() == 1)[0])
    else:
        idx = np.random.choice(len(probs), p=probs)
    return divmod(idx, 3)  # 默认 MorpionGame 是 3x3

# ────────────────────────────────────────────────────────────────
# 6.  在 X 落子之后，判定这一步属于哪种战术事件，并返回四个 0/1 标志位
# ────────────────────────────────────────────────────────────────

def classify_move(before_flat: np.ndarray, idx: int, player: int, n: int) -> Dict[str, int]:
    after_flat = before_flat.copy()
    after_flat[idx] = player
    opp = -player

    att_3 = int(check_win_flat(after_flat, n, player))
    att_2 = 0
    for line in gen_win_lines(n):
        vals = after_flat[line]
        if np.count_nonzero(vals == player) == n - 1 and np.count_nonzero(vals == 0) == 1:
            att_2 = 1
            break

    empeche_3 = empeche_2 = 0
    for line in gen_win_lines(n):
        if idx not in line:
            continue
        vals_before = before_flat[line]
        nb_opp = np.count_nonzero(vals_before == opp)
        nb_emp = np.count_nonzero(vals_before == 0)
        if nb_opp == n - 1 and nb_emp == 1:
            empeche_3 = 1
            break
        if nb_opp == n - 2 and nb_emp == 2:
            empeche_2 = 1
    return {"att_3": att_3, "att_2": att_2, "empeche_3": empeche_3, "empeche_2": empeche_2}

# ────────────────────────────────────────────────────────────────
# 7.  AI vs AI x10局
# ────────────────────────────────────────────────────────────────

def main():
    ckpt = PROJ_ROOT / "policy_reinforce_player1_aiFirst.pt"
    model_X = MorpionNet(); model_X.load_state_dict(torch.load(ckpt)); model_X.eval()
    model_O = MorpionNet(); model_O.load_state_dict(torch.load(ckpt)); model_O.eval()

    for g in range(1, 11):
        game = MorpionGame()
        stats = {"att_3": 0, "att_2": 0, "empeche_3": 0, "empeche_2": 0}
        print("\n" + "=" * 22 + f"  第 {g} 局  " + "=" * 22)
        print_board(game.board)

        while not game.is_terminal():
            player = game.current_player
            model = model_X if player == 1 else model_O
            before = game.get_flat_board()
            r, c = ai_move(game, model)
            move_idx = r * 3 + c
            game.make_move((r, c))

            if player == 1:
                delta = classify_move(before, move_idx, player, 3)
                for k, v in delta.items():
                    stats[k] += v
                delta_str = ", ".join(f"{k}:{v}" for k, v in delta.items())
                print(f"X 落子 ({r+1},{c+1})  | Δ{{{delta_str}}}")
            else:
                print(f"O 落子 ({r+1},{c+1})")

            print_board(game.board)

        winner = game.check_winner()
        outcome = {1: "X 赢", -1: "O 赢", 0: "平局"}[winner]
        print(f"结果: {outcome}\nAI-1 (X) 战术统计: {stats}")


if __name__ == "__main__":
    main()