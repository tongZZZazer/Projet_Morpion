from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter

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

def ai_move(game: MorpionGame, model: MorpionNet) -> Tuple[int, int]:
    flat = torch.tensor(game.get_flat_board(), dtype=torch.float32).unsqueeze(0)
    mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)
    with torch.no_grad():
        logits = model(flat) + torch.log(mask + 1e-10)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    valid_moves = np.where(mask.squeeze(0).numpy() == 1)[0]
    if len(valid_moves) == 0:
        raise RuntimeError("No valid moves available!")
    valid_probs = probs[valid_moves]
    idx = valid_moves[np.argmax(valid_probs)]
    return divmod(idx, 3)

def classify_move(before_flat: np.ndarray, idx: int, player: int, n: int) -> int:
    after_flat = before_flat.copy()
    after_flat[idx] = player
    opp = -player

    if check_win_flat(after_flat, n, player):
        return 1
    for line in gen_win_lines(n):
        vals = after_flat[line]
        if np.count_nonzero(vals == player) == n - 1 and np.count_nonzero(vals == 0) == 1:
            return 3
    for line in gen_win_lines(n):
        if idx not in line:
            continue
        vals_before = before_flat[line]
        nb_opp = np.count_nonzero(vals_before == opp)
        nb_emp = np.count_nonzero(vals_before == 0)
        if nb_opp == n - 1 and nb_emp == 1:
            return 2
        if nb_opp == n - 2 and nb_emp == 2:
            return 4
    return 0

def main() -> None:
    model_X = MorpionNet()
    model_X.load_state_dict(torch.load(PROJ_ROOT / "policy_reinforce_player1_aiFirst.pt"))
    model_X.eval()

    model_O = MorpionNet()
    model_O.load_state_dict(torch.load(PROJ_ROOT / "policy_reinforce_player2_aiSecond.pt"))
    model_O.eval()

    unique_strategies: Set[str] = set()
    position_counter: Counter = Counter()

    for g in range(1, 1001):  # 2000局
        game = MorpionGame()
        strategy_sequence: List[int] = []
        position_sequence: List[int] = []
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

            if player == 1:
                strategy_code = classify_move(before, move_idx, player, 3)
                strategy_sequence.append(strategy_code)
                position_num = r * 3 + c + 1  # 位置编号 1~9
                position_sequence.append(position_num)

        strategy_str = "->".join(map(str, strategy_sequence))
        position_str = "->".join(map(str, position_sequence))
        unique_strategies.add(strategy_str)
        position_counter[position_str] += 1
        
        # 打印每局
        print(f"第 {g} 局 X 的策略序列 : {strategy_str}")
        print(f"第 {g} 局 X 的落子位置序列 : {position_str}\n")

    # 打印所有不重复策略序列
    print("\n=== 所有不重复的 X 策略序列 ===")
    for seq in sorted(unique_strategies):
        print(seq)

    # 打印所有不重复落子位置序列 + 出现次数
    print("\n=== 所有不重复的 X 落子位置序列 ===")
    for seq, count in position_counter.most_common():
        print(f"{seq} (出现次数: {count})")

if __name__ == "__main__":
    main()
