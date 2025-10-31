import torch
import numpy as np
import sys
import os
import random

# 加入项目根目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

MODEL_PATH = "model_1000.pt"
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3
NUM_GAMES = 100


def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    return model


def simulate_games():
    model = load_model()
    unique_ai_sequences = set()

    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
        current_ai_moves = []

        while not game.is_terminal():
            if game.current_player == 1:
                # AI 回合
                pi = run_mcts(game, n_simulations=30, net=model)
                action = np.argmax(pi)
                action_id = action + 1  # 编号从1开始
                current_ai_moves.append(action_id)
            else:
                # 随机玩家回合
                valid = game.get_flat_valid_moves()
                valid_actions = [i for i, v in enumerate(valid) if v == 1]
                action = random.choice(valid_actions)

            move = (action // game.board_cols, action % game.board_cols)
            game.make_move(move)

        print(f"第 {game_id} 局 AI 落子位置编号: {current_ai_moves}")
        unique_ai_sequences.add(tuple(current_ai_moves))  # 使用 tuple 来加入 set

    print(f"\n共模拟 {NUM_GAMES} 局，AI 不重复的完整落子序列有 {len(unique_ai_sequences)} 种：")
    for seq in sorted(unique_ai_sequences):
        print(seq)


if __name__ == "__main__":
    simulate_games()
