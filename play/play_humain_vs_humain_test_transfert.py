import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from game.transfert_morpion import MorpionGame

def human_vs_human():
    game = MorpionGame()
    game.print_board()

    while not game.is_terminal():
        print(f"Player {game.current_player}'s turn (X=1, O=-1)")
        try:
            move = input("Enter move as row,col (e.g., 1,3): ")
            i, j = map(int, move.strip().split(","))
            i -= 1  # 转换为 0-based
            j -= 1
            game.make_move((i, j))
        except Exception:
            print("Invalid move. Try again.")
            continue

        game.print_board()

    winner = game.check_winner()
    if winner == 0:
        print("Match null !")
    else:
        print(f"Joueur {winner} gagne !")

if __name__ == "__main__":
    human_vs_human()
