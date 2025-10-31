import sys
import os

# 把根目录（projet_morpion）加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.morpion import MorpionGame
from ai.mcs_ai import monte_carlo_move

def play_vs_ai():
    print("欢迎来到人类 vs AI 的井字棋对战！")
    print("你是玩家 X, 输入坐标格式 : 1,3")
    game = MorpionGame()

    while not game.is_terminal():
        game.print_board()

        if game.current_player == 1:
            # 人类玩家回合
            print("你的回合 (X)")
            try:
                move_input = input("请输入你的落子位置（行,列）: ")
                i, j = map(int, move_input.strip().split(","))
                i -= 1  # 转为 0-based
                j -= 1
                game.make_move((i, j))
            except Exception as e:
                print("输入无效，请输入 1~3 范围内的坐标, 例如 : 1,3")
                continue
        else:
            # AI 回合
            print("monte carlo 正在思考...")
            try:
                ai_move = monte_carlo_move(game, num_simulations=800)
                print(f"AI 落子位置：({ai_move[0]+1},{ai_move[1]+1})")
                game.make_move(ai_move)
            except Exception as e:
                print("AI 无法落子：", e)
                break

    # 游戏结束，打印最终棋盘和结果
    game.print_board()
    winner = game.check_winner()

    if winner == 1:
        print("恭喜你人类，你竟然赢了！")
    elif winner == -1:
        print("AI 获胜，人类你被打败了。")
    else:
        print("平局，双方打成平手！")

if __name__ == "__main__":
    play_vs_ai()
