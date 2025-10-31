from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import numpy as np

# 解析项目根目录路径，从而导入已有的模块
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJ_ROOT))

from game.morpion import MorpionGame
from ai.nn_supervise import MorpionNet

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

def board_to_str(board: np.ndarray) -> str:
    symbols = {1: "X", -1: "O", 0: "."}
    rows = ["  " + " ".join("123"[: board.shape[1]])]
    for i, row in enumerate(board):
        rows.append(str(i + 1) + " " + " ".join(symbols[cell] for cell in row))
    return "\n".join(rows)

def print_board(board: np.ndarray):
    print(board_to_str(board))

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
    return divmod(idx, 3)

def classify_move(before_flat: np.ndarray, idx: int, player: int, n: int) -> Dict[str, bool]:
    after_flat = before_flat.copy()
    after_flat[idx] = player
    opp = -player

    att_3 = check_win_flat(after_flat, n, player)
    att_2 = False
    for line in gen_win_lines(n):
        vals = after_flat[line]
        if np.count_nonzero(vals == player) == n - 1 and np.count_nonzero(vals == 0) == 1:
            att_2 = True
            break

    empeche_3 = False
    empeche_2 = False
    for line in gen_win_lines(n):
        if idx not in line:
            continue
        vals_before = before_flat[line]
        nb_opp = np.count_nonzero(vals_before == opp)
        nb_emp = np.count_nonzero(vals_before == 0)
        if nb_opp == n - 1 and nb_emp == 1:
            empeche_3 = True
            break
        if nb_opp == n - 2 and nb_emp == 2:
            empeche_2 = True
    random_flag = not (att_3 or att_2 or empeche_3 or empeche_2)
    return {
        "att_3": att_3,
        "att_2": att_2,
        "empeche_3": empeche_3,
        "empeche_2": empeche_2,
        "random": random_flag,
    }

def format_move_message(player: int, delta: Dict[str, bool], r: int, c: int) -> str:
    player_sym = "X" if player == 1 else "O"
    opp_sym = "O" if player == 1 else "X"
    if delta["att_3"]:
        return f"line2({player_sym}) : mark({r+1},{c+1}) pour d'alligner 3 coups"
    elif delta["empeche_3"]:
        return f"line2({opp_sym}) : mark({r+1},{c+1}) pour empêcher {opp_sym} d'alligner 3 coups"
    elif delta["att_2"]:
        return f"line1({player_sym}) : mark({r+1},{c+1}) pour d'alligner 2 coups"
    elif delta["empeche_2"]:
        return f"line1({opp_sym}) : mark({r+1},{c+1}) pour empêcher {opp_sym} d'alligner 2 coups"
    elif delta["random"]:
        return f"mark({r+1},{c+1}) avec i,j random"
    return ""

def main() -> None:
    model_X = MorpionNet()
    model_X.load_state_dict(torch.load(PROJ_ROOT / "policy_reinforce_player1_aiFirst.pt"))
    model_X.eval()

    model_O = MorpionNet()
    model_O.load_state_dict(torch.load(PROJ_ROOT / "policy_reinforce_player2_aiSecond.pt"))
    model_O.eval()

    for g in range(1, 11):
        game = MorpionGame()
        stats = {"att_3": 0, "att_2": 0, "empeche_3": 0, "empeche_2": 0}
        print("\n" + "=" * 22 + f"  第 {g} 局  " + "=" * 22)

        o_random_opening_played = False

        while not game.is_terminal():
            player = game.current_player
            before = game.get_flat_board()

            if player == 1:
                r, c = ai_move(game, model_X)
            else:
                if not o_random_opening_played:
                    r, c = random.choice(game.get_valid_moves())
                    o_random_opening_played = True
                else:
                    r, c = ai_move(game, model_O)

            move_idx = r * 3 + c
            game.make_move((r, c))

            # 这里加了首个落子标记
            if player == 1:
                x_moves = sum(1 for row in game.board for cell in row if cell == 1)
                if x_moves == 1:  # 刚刚落完，首个落子
                    message = f"mark({r+1},{c+1}) pour le premier pas"
                else:
                    delta = classify_move(before, move_idx, player, 3)
                    message = format_move_message(player, delta, r, c)
                    for k in ("att_3", "att_2", "empeche_3", "empeche_2"):
                        if delta[k]:
                            stats[k] += 1
            else:
                delta = classify_move(before, move_idx, player, 3)
                message = format_move_message(player, delta, r, c)

            print_board(game.board)
            if message:
                print(message)
            print("-" * 50)

        winner = game.check_winner()
        outcome = {1: "X 赢", -1: "O 赢", 0: "平局"}[winner]
        print(f"结果: {outcome}\nAI-1 (X) 战术统计: {stats}\n")

if __name__ == "__main__":
    main()
