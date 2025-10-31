import torch
import numpy as np
from tqdm import tqdm

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.transfert_morpion import MorpionGame
from train.train_transfert_generalised_alpha_zero import AlphaZeroNet, run_mcts

"""
    评估模型对战
    100 vs 200 --> winner vs 300...
"""

MODEL_PATHS = [f"model_{i}.pt" for i in range(100, 1100, 100)]
N_MATCHES = 100
BOARD_SIZE = (3, 4)
WIN_LENGTH = 3


def load_model(path):
    model = AlphaZeroNet(BOARD_SIZE, BOARD_SIZE[0] * BOARD_SIZE[1])
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def play_single_game(model1, model2):
    game = MorpionGame(*BOARD_SIZE, win_length=WIN_LENGTH)
    models = {1: model1, -1: model2}

    while not game.is_terminal():
        current_model = models[game.current_player]
        pi = run_mcts(game, n_simulations=30, net=current_model)
        action = np.random.choice(len(pi), p=pi)
        game.make_move((action // game.board_cols, action % game.board_cols))

    winner = game.check_winner()
    return winner


def evaluate_pair(modelA_path, modelB_path, n_matches=100):
    modelA = load_model(modelA_path)
    modelB = load_model(modelB_path)
    winA, winB, draw = 0, 0, 0

    for i in tqdm(range(n_matches), desc=f"{modelA_path} vs {modelB_path}"):
        if i % 2 == 0:
            result = play_single_game(modelA, modelB)
        else:
            result = play_single_game(modelB, modelA)
            result *= -1  # reverse since modelA is second

        if result == 1:
            winA += 1
        elif result == -1:
            winB += 1
        else:
            draw += 1

    return winA, winB, draw


def tournament():
    current_best = MODEL_PATHS[0]
    for challenger in MODEL_PATHS[1:]:
        winA, winB, draw = evaluate_pair(current_best, challenger, N_MATCHES)
        print(f"\n{current_best} vs {challenger}")
        print(f"{current_best} wins: {winA}, {challenger} wins: {winB}, draws: {draw}")
        if winB > winA:
            current_best = challenger
            print(f"-> New best model: {current_best}")
        else:
            print(f"-> Still best: {current_best}")

    print(f"\nFinal best model: {current_best}")


if __name__ == "__main__":
    tournament()





"""
| play           | winner | taux    |
| -------------- | ------ | ------- |
| 100 vs 200     | 200    | 54%     |
| 200 vs 300-600 | 200    | 连胜     |
| 200 vs 700     | 700    | 51%     |
| 700 vs 800     | 800    | 56%     |
| 800 vs 900     | 900    | 53%     |
| 900 vs 1000    | 1000   | 59%     |

"""