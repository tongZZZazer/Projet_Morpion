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
NUM_GAMES = 5


def load_model():
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    return model


def simulate_games():
    model = load_model()
    win_sequences = set()
    lose_sequences = set()

    for game_id in range(1, NUM_GAMES + 1):
        game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
        current_ai_moves = []
        current_random_moves = []

        while not game.is_terminal():
            if game.current_player == 1:
                probs = run_mcts(game, n_simulations=30, net=model)
                action = np.argmax(probs)
                action_id = action + 1
                move_str = f"{action_id}({probs[action]:.2f})"  # ✅ 显示访问概率
                current_ai_moves.append(move_str)
            else:
                valid = game.get_flat_valid_moves()
                valid_actions = [i for i, v in enumerate(valid) if v == 1]
                action = random.choice(valid_actions)
                action_id = action + 1
                current_random_moves.append(action_id)

            move = (action // game.board_cols, action % game.board_cols)
            game.make_move(move)

        result = game.check_winner()
        if result == 1:
            win_sequences.add(tuple(int(x.split("(")[0]) for x in current_ai_moves))
            outcome = "AI胜"
        elif result == -1:
            lose_sequences.add(tuple(int(x.split("(")[0]) for x in current_ai_moves))
            outcome = "AI负"
        else:
            outcome = "平局"

        print(f"\n第 {game_id} 局结果: {outcome}")
        print(f"AI liste num :      {current_ai_moves}")
        print(f"Random liste num : {current_random_moves}")

    print("\n=== AI WIN 的落子序列（不重复） ===")
    for seq in sorted(win_sequences):
        print(seq)

    print("\n=== AI LOSS 的落子序列（不重复） ===")
    for seq in sorted(lose_sequences):
        print(seq)




if __name__ == "__main__":
    simulate_games()
