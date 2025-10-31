import torch
import torch.nn.functional as F
import numpy as np

import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.nn_supervise import MorpionNet

def print_board(game):
    board = game.board
    print("\n  1 2 3")
    for i in range(3):
        row = str(i + 1) + " "
        for j in range(3):
            cell = board[i, j]
            if cell == 1:
                row += "X "
            elif cell == -1:
                row += "O "
            else:
                row += ". "
        print(row)
    print()

def get_human_move(game):
    while True:
        move = input("votre tour, par exemple 1,3 : ")
        try:
            i, j = map(int, move.strip().split(','))
            i -= 1
            j -= 1
            if (i, j) in game.get_valid_moves():
                return (i, j)
            else:
                print("move invalide, essayez à nouveau.")
        except:
            print("format invalide, essayez à nouveau.")

def ai_move(game, model):
    board = game.get_flat_board().astype(np.float32)
    state_tensor = torch.tensor(board).unsqueeze(0)
    valid_mask = torch.tensor(game.get_flat_valid_moves()).unsqueeze(0)

    with torch.no_grad():
        logits = model(state_tensor)
        logits = logits + torch.log(valid_mask + 1e-10)
        probs = F.softmax(logits, dim=-1)

        # 避免 nan 或全为 0 的概率
        if torch.isnan(probs).any() or torch.all(probs == 0):
            valid_indices = np.where(valid_mask.squeeze(0).numpy() == 1)[0]
            fallback = valid_indices[0]
            return divmod(fallback, 3)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()
        i, j = divmod(action, 3)

        # 再次保险校验是否合法
        if (i, j) not in game.get_valid_moves():
            valid_indices = np.where(valid_mask.squeeze(0).numpy() == 1)[0]
            best_index = valid_indices[np.argmax(probs.squeeze(0)[valid_indices].numpy())]
            i, j = divmod(best_index, 3)

        return (i, j)
    
def ask_human_player():
    while True:
        try:
            hp = int(input("Si vous voulez commencer en premier, saisissez 1 (X), sinon saisissez -1 (O) : "))
            if hp in (1, -1):
                return hp
            else:
                print("Entrée invalide : veuillez saisir uniquement 1 ou -1.")
        except ValueError:
            print("Format invalide : entrez un nombre (1 ou -1).")


def play():
    human_player = ask_human_player()
    
    # 根据先手/后手加载不同模型
    model = MorpionNet()
    if human_player == 1:
        model.load_state_dict(torch.load("policy_reinforce_player2_aiSecond.pt"))  # AI 后手
        print("Vous jouez en premier (X). L'IA joue en second.")
    else:
        model.load_state_dict(torch.load("policy_reinforce_player1_aiFirst.pt"))   # AI 先手
        print("Vous jouez en second (O). L'IA joue en premier.")
    model.eval()

    game = MorpionGame()
    game.current_player = 1  # 游戏一开始是 X（先手）

    print("On commence la partie !")
    print_board(game)

    while not game.is_terminal():
        if game.current_player == human_player:
            move = get_human_move(game)
        else:
            move = ai_move(game, model)
            print(f"AI joue : {move[0]+1}, {move[1]+1}")
        game.make_move(move)
        print_board(game)

    winner = game.check_winner()
    if winner == 0:
        print("Match nul !")
    elif winner == human_player:
        print("Vous avez gagné !")
    else:
        print("L'IA a gagné !")

if __name__ == "__main__":
    play()
