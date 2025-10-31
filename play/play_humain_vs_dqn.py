import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.dqn_ai import DQN, DQNAgent
import torch

model = DQN()
model.load_state_dict(torch.load("dqn_model.pt"))
model.eval()
agent = DQNAgent(model, epsilon=0)

game = MorpionGame()

human_player = int(input("Do you want to play first? (1: Yes, -1: No): "))
game.current_player = 1  # always start with player 1

def print_board(board):
    symbols = {0: ".", 1: "X", -1: "O"}
    for i in range(3):
        print(" ".join(symbols[board[i][j]] for j in range(3)))
    print()

while not game.is_terminal():
    print_board(game.board)
    if game.current_player == human_player:
        move = input("Enter your move (row,col) from 1 to 3 (e.g. 1,2): ")
        i, j = map(int, move.strip().split(","))
        game.make_move((i-1, j-1))
    else:
        state = game.get_flat_board()
        valid_actions = [i * 3 + j for i, j in game.get_valid_moves()]
        action = agent.select_action(state, valid_actions)
        i, j = divmod(action, 3)
        game.make_move((i, j))

print_board(game.board)
winner = game.check_winner()
print("Draw!" if winner == 0 else f"{'You' if winner == human_player else 'AI'} won!")
