import random
import matplotlib.pyplot as plt

import sys
import os

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai.mcs_ai import monte_carlo_move
from game.morpion import MorpionGame

# 这里模拟的对战是 Monte Carlo AI 对战 DummyAgent（随机 AI）

# Dummy Agent：随机选择合法动作
def dummy_agent(game):
    return random.choice(game.get_valid_moves())

# Monte Carlo Agent 函数工厂（function factory）（返回一个函数）
# 这个外部函数的作用是生产一个函数，该函数会根据传入的模拟次数，返回一个新的 agent 函数
def monte_carlo_agent_factory(simulations):
    def agent(game):
        return monte_carlo_move(game, num_simulations=simulations)
    return agent

# 模拟一整局游戏，返回 'win' / 'draw' / 'lose'
def simulate_game(agent_A_func, agent_B_func):
    game = MorpionGame()
    # 创建一个映射，1 表示当前玩家是 agent_A，-1 是 agent_B。
    current_agent = {1: agent_A_func, -1: agent_B_func}

    while not game.is_terminal():
        # 根据当前玩家（1 或 -1）调用相应智能体函数。
        # 并将游戏副本 game.clone() 传入，防止破坏原始状态。
        move = current_agent[game.current_player](game.clone())
        game.make_move(move)

    winner = game.check_winner()
    if winner == 1:
        return 'win'
    elif winner == 0:
        return 'draw'
    else:
        return 'lose'

# 评估多个模拟次数的胜率表现，并画图
def evaluate_simulation_counts():
    # simulate_counts 是 AI 每次思考的深度
    simulate_counts = [10, 50, 100, 500, 800, 1000]
    results = {}

    for sim in simulate_counts:
        # 初始化胜/平/负计数器
        wins, draws, losses = 0, 0, 0
        # 用当前 sim 值创建一个 Monte Carlo 智能体
        agent_A = monte_carlo_agent_factory(sim)
        # 对手opponent 使用dummy_agent
        opponent = dummy_agent
        
        # 这个循环是为了模拟，在这个思考深度sim的AI中玩多少盘棋，用来统计平均胜率
        # 模拟 100 局 Monte Carlo AI vs 随机 AI。
        for _ in range(100): 
            result = simulate_game(agent_A, opponent)
            if result == 'win':
                wins += 1
            elif result == 'draw':
                draws += 1
            else:
                losses += 1

        win_rate = wins / 100
        results[sim] = win_rate
        print(f"Sim {sim:4d}: Win={wins}, Draw={draws}, Lose={losses}, Win Rate={win_rate:.2f}")

    # 找到最优模拟次数
    best_sim = max(results, key=results.get)
    print(f"\n 最优模拟次数是 {best_sim}，胜率为 {results[best_sim]:.2f}")

    # 绘图：模拟次数 vs 胜率
    plt.plot(list(results.keys()), list(results.values()), marker='o')
    plt.xlabel("模拟次数 (simulations per move)")
    plt.ylabel("胜率 (Win Rate)")
    plt.title("Monte Carlo AI 不同模拟次数性能比较")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_simulation_counts()
