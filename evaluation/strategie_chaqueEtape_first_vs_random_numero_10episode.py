from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Tuple, Set

import torch
import torch.nn.functional as F
import numpy as np

"""
    关注每步的过程
    进行10轮对战 X由aiFirst控制 O为随机玩家 打印10局检验是否解释正确
"""

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJ_ROOT))

from game.morpion import MorpionGame
from ai.nn_supervise import MorpionNet

def ai_move(game: MorpionGame, model: MorpionNet) -> Tuple[int, int]:
    flat = torch.tensor(game.get_flat_board(), dtype=torch.float32).unsqueeze(0)
    mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)
    with torch.no_grad():
        logits = model(flat) + torch.log(mask + 1e-10)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    valid_moves = np.where(mask.squeeze(0).numpy() == 1)[0]
    if len(valid_moves) == 0:
        raise RuntimeError("No valid moves available for AI!")
    valid_probs = probs[valid_moves]
    idx = valid_moves[np.argmax(valid_probs)]
    return divmod(idx, 3)

def classify_move(before_flat: np.ndarray, idx: int, player: int, n: int) -> int:
    after_flat = before_flat.copy()
    after_flat[idx] = player
    opp = -player

    if check_win_flat(after_flat, n, player):
        return 1  # essayer d'alligner 3

    for line in gen_win_lines(n):
        vals = after_flat[line]
        if np.count_nonzero(vals == player) == n - 1 and np.count_nonzero(vals == 0) == 1:
            return 3  # essayer d'alligner 2

    for line in gen_win_lines(n):
        if idx not in line:
            continue
        vals_before = before_flat[line]
        nb_opp = np.count_nonzero(vals_before == opp)
        nb_emp = np.count_nonzero(vals_before == 0)
        if nb_opp == n - 1 and nb_emp == 1:
            return 2  # essayer d'empecher 3
        if nb_opp == n - 2 and nb_emp == 2:
            return 4  # essayer d'empecher 2

    return 0  # jouer par hasard

def gen_win_lines(n: int) -> List[List[int]]:
    lines = []
    for r in range(n):
        lines.append([r * n + c for c in range(n)])
    for c in range(n):
        lines.append([r * n + c for r in range(n)])
    lines.append([i * n + i for i in range(n)])
    lines.append([i * n + (n - 1 - i) for i in range(n)])
    return lines

def check_win_flat(flat: np.ndarray, n: int, player: int) -> bool:
    target = n * player
    for line in gen_win_lines(n):
        if flat[line].sum() == target:
            return True
    return False

def print_board(board: np.ndarray):
    symbols = {1: "X", -1: "O", 0: "."}
    rows = ["  " + " ".join("123")]
    for i, row in enumerate(board):
        rows.append(str(i + 1) + " " + " ".join(symbols[cell] for cell in row))
    print("\n".join(rows))

def main() -> None:
    model_X = MorpionNet()
    model_X.load_state_dict(torch.load(PROJ_ROOT / "policy_reinforce_player1_aiFirst.pt"))
    model_X.eval()

    unique_strategies: Set[str] = set()

    for g in range(1, 11):  # 只跑10局
        game = MorpionGame()
        strategy_sequence: List[int] = []

        print(f"\n=== 第 {g} 局 ===")

        while not game.is_terminal():
            player = game.current_player
            before = game.get_flat_board()

            if player == 1:
                r, c = ai_move(game, model_X)
                if (r, c) not in game.get_valid_moves():
                    raise RuntimeError(f"AI selected invalid move at {(r, c)}")
                game.make_move((r, c))
                strategy_code = classify_move(before, r * 3 + c, player, 3)
                strategy_sequence.append(strategy_code)
                print(f"\nX 落子：({r+1}, {c+1})")
            else:
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break
                r, c = random.choice(valid_moves)
                game.make_move((r, c))
                print(f"\nO 落子：({r+1}, {c+1})")

            # 打印棋盘
            print_board(game.board)

        strategy_str = "->".join(map(str, strategy_sequence))
        unique_strategies.add(strategy_str)
        print(f"\n第 {g} 局 X 的策略序列 : {strategy_str}")

    print("\n=== 所有不重复的 X 策略序列 ===")
    for seq in sorted(unique_strategies):
        print(seq)

if __name__ == "__main__":
    main()
