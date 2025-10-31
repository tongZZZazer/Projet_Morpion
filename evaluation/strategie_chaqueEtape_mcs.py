from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import sys
from typing import Dict, List
import numpy as np

"""
    关注每步的过程
    进行10轮对战 双方都由mcs来控制
"""

# Path setup to import project modules
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJ_ROOT))

from game.morpion import MorpionGame
from ai.mcs_ai import monte_carlo_move

# ────────────────────────────────────────────────────────────────
# Tactical classification helpers
# ────────────────────────────────────────────────────────────────

def gen_win_lines(n: int) -> List[List[int]]:
    return (
        [[r * n + c for c in range(n)] for r in range(n)] +
        [[r * n + c for r in range(n)] for c in range(n)] +
        [[i * n + i for i in range(n)], [i * n + (n - 1 - i) for i in range(n)]]
    )


def check_win_flat(flat: np.ndarray, player: int, n: int = 3) -> bool:
    return any(flat[line].sum() == player * n for line in gen_win_lines(n))


def classify_move(flat_before: np.ndarray, move_idx: int, player: int, n: int = 3) -> Dict[str, bool]:
    after = flat_before.copy()
    after[move_idx] = player
    att_3 = check_win_flat(after, player, n)

    att_2 = any(
        np.count_nonzero(after[line] == player) == n - 1 and np.count_nonzero(after[line] == 0) == 1
        for line in gen_win_lines(n)
    )

    empeche_3 = any(
        move_idx in line and
        np.count_nonzero(flat_before[line] == -player) == n - 1 and
        np.count_nonzero(flat_before[line] == 0) == 1
        for line in gen_win_lines(n)
    )

    empeche_2 = any(
        move_idx in line and
        np.count_nonzero(flat_before[line] == -player) == n - 2 and
        np.count_nonzero(flat_before[line] == 0) == 2
        for line in gen_win_lines(n)
    )

    return {
        "att_3": att_3,
        "att_2": att_2,
        "empeche_3": empeche_3,
        "empeche_2": empeche_2,
        "random": not (att_3 or att_2 or empeche_3 or empeche_2)
    }


def board_to_str(board: np.ndarray) -> str:
    symbols = {1: "X", -1: "O", 0: "."}
    rows = ["  1 2 3"]
    for i, row in enumerate(board):
        rows.append(f"{i + 1} " + " ".join(symbols[cell] for cell in row))
    return "\n".join(rows)


def format_move(player: int, delta: Dict[str, bool], r: int, c: int) -> str:
    p_sym = "X" if player == 1 else "O"
    o_sym = "O" if player == 1 else "X"
    if delta["att_3"]:
        return f"line2({p_sym}) : mark({r+1},{c+1}) pour d'alligner 3 coups"
    if delta["empeche_3"]:
        return f"line2({o_sym}) : mark({r+1},{c+1}) pour empêcher {o_sym} d'alligner 3 coups"
    if delta["att_2"]:
        return f"line1({p_sym}) : mark({r+1},{c+1}) pour d'alligner 2 coups"
    if delta["empeche_2"]:
        return f"line1({o_sym}) : mark({r+1},{c+1}) pour empêcher {o_sym} d'alligner 2 coups"
    return f"mark({r+1},{c+1}) avec i,j random"


# ────────────────────────────────────────────────────────────────
# Symmetric Monte Carlo Move (fixed player perspective)
# ────────────────────────────────────────────────────────────────

def monte_carlo_symmetric_move(game: MorpionGame, sims: int) -> tuple[int, int]:
    cloned = deepcopy(game)
    if cloned.current_player == -1:
        cloned.board = -cloned.board
        cloned.current_player = 1
        move = monte_carlo_move(cloned, num_simulations=sims)
        return move[0], move[1]
    return monte_carlo_move(cloned, num_simulations=sims)


# ────────────────────────────────────────────────────────────────
# Match loop: play two full games
# ────────────────────────────────────────────────────────────────

def main():
    for g in range(1, 3):
        game = MorpionGame()
        print("\n" + "=" * 22 + f"  GAME {g}  " + "=" * 22)

        while not game.is_terminal():
            player = game.current_player
            flat_before = game.get_flat_board()
            r, c = monte_carlo_symmetric_move(game, sims=3000)
            move_idx = r * 3 + c
            game.make_move((r, c))

            delta = classify_move(flat_before, move_idx, player)

            print(board_to_str(game.board))
            print(format_move(player, delta, r, c))
            print("-" * 50)

        result = {1: "X wins", -1: "O wins", 0: "Draw"}[game.check_winner()]
        print(f"RESULT: {result}\n")


if __name__ == "__main__":
    main()
