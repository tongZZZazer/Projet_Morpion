# evaluation/evaluate_meilleur_performance_aplhaZero_3x3.py
import os
import sys
import random
import numpy as np
import torch
from tqdm import tqdm

# === 项目根目录 ===
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# === 3x3 环境 & 3x3 AlphaZeroNet ===
from game.morpion import MorpionGame            # 3x3 版本，没有 board_cols/rows
from ai.alpha_model_3x3 import AlphaZeroNet
from ai.mcts_ai import MCTS                     # 需能在 3x3 上工作

# -------- 配置 --------
BOARD_SIZE = (3, 3)
ACTION_DIM = 9
WIN_LENGTH = 3
N_MATCHES = 100
MCTS_SIMULATIONS = 50
SEED = 42

# 你要评测的 10 个 checkpoint
MODEL_PATHS = [f"model_3x3_iter{i}.pt" for i in range(10, 101, 10)]

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def get_rows_cols(game: MorpionGame):
    """兼容两种实现：优先取属性，否则从 board 形状推断。"""
    rows = getattr(game, "board_rows", None)
    cols = getattr(game, "board_cols", None)
    if rows is None or cols is None:
        rows, cols = game.board.shape  # morpion.py 3x3 的典型实现
    return rows, cols

def load_model(path: str) -> AlphaZeroNet:
    """加载 3x3 AlphaZero 网络权重（支持 state_dict 或带元信息的 ckpt）。"""
    model = AlphaZeroNet(board_size=BOARD_SIZE, action_dim=ACTION_DIM)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model

def play_single_game(model_first: AlphaZeroNet, model_second: AlphaZeroNet) -> int:
    """
    model_first 先手（X=1），model_second 后手（O=-1），打一局；
    返回赢家：1（先手赢）/ -1（后手赢）/ 0（平局）。
    """
    game = MorpionGame()  # 3x3
    mcts_first  = MCTS(model=model_first,  simulations=MCTS_SIMULATIONS, c_puct=1.0)
    mcts_second = MCTS(model=model_second, simulations=MCTS_SIMULATIONS, c_puct=1.0)

    rows, cols = get_rows_cols(game)

    while not game.is_terminal():
        if game.current_player == 1:
            pi = mcts_first.run(game)    # 长度应为 ACTION_DIM=9
        else:
            pi = mcts_second.run(game)

        valid = game.get_valid_moves()
        # 从合法动作中取出对应的概率
        probs = np.array([pi[r * cols + c] for (r, c) in valid], dtype=np.float32)
        if probs.sum() <= 0 or np.isnan(probs).any():
            move = random.choice(valid)  # 兜底
        else:
            probs = probs / probs.sum()
            idx = np.random.choice(len(valid), p=probs)
            move = valid[idx]

        game.make_move(move)

    return game.check_winner()

def evaluate_pair(path_A: str, path_B: str, n_matches: int = N_MATCHES):
    """
    A vs B，打 n_matches 局：
      - 偶数局：A 先手
      - 奇数局：B 先手（赛后把结果翻回到 A 的视角）
    返回：A胜、B胜、平。
    """
    model_A = load_model(path_A)
    model_B = load_model(path_B)

    win_A = win_B = draw = 0
    for i in tqdm(range(n_matches), desc=f"{os.path.basename(path_A)} vs {os.path.basename(path_B)}"):
        if i % 2 == 0:
            # A 先手
            result = play_single_game(model_A, model_B)
        else:
            # B 先手；把结果翻回到 A 的视角
            result = play_single_game(model_B, model_A)
            result *= -1

        if result == 1:
            win_A += 1
        elif result == -1:
            win_B += 1
        else:
            draw += 1

    return win_A, win_B, draw

def tournament():
    """
    擂台制：以 MODEL_PATHS[0] 为 current_best，依次挑战后续模型。
    """
    assert len(MODEL_PATHS) >= 2, "需要至少两个模型进行对战评测。"
    current_best = MODEL_PATHS[0]

    print("\n=== 评测顺序（擂台制）===")
    for p in MODEL_PATHS:
        print(" -", p)

    for challenger in MODEL_PATHS[1:]:
        winA, winB, draw = evaluate_pair(current_best, challenger, N_MATCHES)
        total = winA + winB + draw
        rateA = 100.0 * winA / total
        rateB = 100.0 * winB / total

        print(f"\n{os.path.basename(current_best)} vs {os.path.basename(challenger)}")
        print(f"A胜: {winA} | B胜: {winB} | 平: {draw} | A胜率: {rateA:.1f}% | B胜率: {rateB:.1f}%")

        if winB > winA:
            current_best = challenger
            print(f"-> 新擂主：{os.path.basename(current_best)}")
        else:
            print(f"-> 保持擂主：{os.path.basename(current_best)}")

    print(f"\n=== 最终擂主：{os.path.basename(current_best)} ===")

if __name__ == "__main__":
    tournament()
