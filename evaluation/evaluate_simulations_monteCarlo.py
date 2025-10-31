import matplotlib.pyplot as plt
from tqdm import trange

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai.mcs_ai import monte_carlo_move
from game.morpion import MorpionGame

# 工厂函数：创建不同 sim 次数的 Monte Carlo agent
def monte_carlo_agent_factory(simulations):
    def agent(game):
        return monte_carlo_move(game, num_simulations=simulations)
    return agent

# 模拟一局 AI vs AI
def simulate_game(agent_A_func, agent_B_func):
    game = MorpionGame()
    current_agent = {1: agent_A_func, -1: agent_B_func}

    while not game.is_terminal():
        move = current_agent[game.current_player](game.clone())
        game.make_move(move)

    winner = game.check_winner()
    if winner == 1:
        return 'A'
    elif winner == 0:
        return 'draw'
    else:
        return 'B'

# Monte Carlo vs Monte Carlo：不同 sim 对战强 AI
def evaluate_mc_vs_mc():
    # test_sims = [10, 100, 200, 800, 1000, 1200, 1400, 1600]
    test_sims = [300, 400, 600, 700]
    reference_sim = 500  # 对照组（中强AI的模拟次数）
    games_per_setting = 20

    results = {}

    for sim in test_sims:
        wins, draws, losses = 0, 0, 0
        agent_A = monte_carlo_agent_factory(sim)
        agent_B = monte_carlo_agent_factory(reference_sim)

        for _ in trange(games_per_setting, desc=f"Sim {sim}", ncols=100):
            result = simulate_game(agent_A, agent_B)
            if result == 'A':
                wins += 1
            elif result == 'draw':
                draws += 1
            else:
                losses += 1

        win_rate = wins / games_per_setting
        results[sim] = win_rate
        print(f"A sim={sim:4d} vs B sim={reference_sim}: Win={wins}, Draw={draws}, Lose={losses}, Win Rate={win_rate:.2f}")

    best_sim = max(results, key=results.get)
    print(f"\n最佳与 sim={reference_sim} 对战胜率的是 sim={best_sim}，胜率为 {results[best_sim]:.2f}")

    # 绘图
    plt.plot(list(results.keys()), list(results.values()), marker='o')
    plt.xlabel("AI A 的模拟次数")
    plt.ylabel(f"AI A 对战 sim={reference_sim} 的胜率")
    plt.title(f"Monte Carlo AI 对战 sim={reference_sim} 的性能比较")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_mc_vs_mc()
