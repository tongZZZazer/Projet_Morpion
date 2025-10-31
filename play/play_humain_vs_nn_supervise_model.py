import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.nn_supervise import MorpionNet, predict_move
import torch

# 加载模型
model = MorpionNet()
model.load_state_dict(torch.load("morpion_model.pt"))

game = MorpionGame()

def print_board(game):
    board = game.board
    print("\n  1 2 3")
    for i in range(3):
        row_str = str(i + 1) + " "
        for j in range(3):
            cell = board[i, j]
            row_str += cell_str(cell) + " "
        print(row_str)
    print()

def cell_str(cell):
    return {1: "X", -1: "O", 0: "."}[cell]

print_board(game)

while not game.is_terminal():
    if game.current_player == 1:
        move = input("Votre coup (ligne,colonne) [1-3]: ")
        try:
            row, col = map(int, move.strip().split(','))
            move = (row - 1, col - 1)
            if move in game.get_valid_moves():
                game.make_move(move)
            else:
                print("Coup invalide. Réessayez.")
                continue
        except:
            print("Format invalide. Exemple correct : 2,3")
            continue
    else:
        print("L'IA réfléchit...")
        move = predict_move(model, game)
        print(f"L'IA joue : {move[0]+1},{move[1]+1}")
        game.make_move(move)
    print_board(game)

winner = game.check_winner()
if winner == 0:
    print("Match nul !")
elif winner == 1:
    print("Joueur 1 (X) gagne !")
elif winner == -1:
    print("IA (O) gagne !")
