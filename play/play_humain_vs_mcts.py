import sys
import os
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.mcts_ai import MCTS, MCTSNode 

# --- Dummy 网络：不依赖模型文件 ---
class DummyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        batch = x.shape[0]
        policy_logits = torch.zeros(batch, 9)  # 均匀策略
        value = torch.zeros(batch, 1)          # 预测价值恒 0
        return policy_logits, value

model = DummyNet()
mcts = MCTS(model=model, simulations=800, c_puct=1.0)

game = MorpionGame()

def cell_str(c):
    return "X" if c == 1 else ("O" if c == -1 else ".")

def print_board(game):
    print("\n  1 2 3")
    for i in range(3):
        row = str(i+1) + " "
        for j in range(3):
            row += cell_str(game.board[i,j]) + " "
        print(row)
    print()

def select_move(pi, valid_moves):
    best_m, best_p = None, -1
    for r,c in valid_moves:
        idx = r*3 + c
        if pi[idx] > best_p:
            best_p = pi[idx]
            best_m = (r,c)
    return best_m

print_board(game)

while not game.is_terminal():
    if game.current_player == 1:
        # ✅ 人类下棋
        move = input("Votre coup (row,col) [1-3]: ").strip()
        try:
            r,c = map(int, move.split(","))
            mv = (r-1, c-1)
            if mv in game.get_valid_moves():
                game.make_move(mv)
            else:
                print("Coup invalide.")
                continue
        except:
            print("Format invalide. Exemple correct : 2,3")
            continue
    else:
        print("MCTS réfléchit...")
        pi = mcts.run(game)    
        mv = select_move(pi, game.get_valid_moves())
        print(f"MCTS joue : {mv[0]+1},{mv[1]+1}")
        game.make_move(mv)

    print_board(game)

winner = game.check_winner()
if winner == 0:
    print("Match nul !")
elif winner == 1:
    print("Joueur (X) gagne !")
else:
    print("MCTS (O) gagne !")
