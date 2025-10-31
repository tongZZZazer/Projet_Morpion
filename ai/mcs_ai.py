# 用来生成随机动作（random.choice()），模拟随机对弈。
import random
# 如果不 clone 的话可以考虑引入深拷贝工具，用来复制游戏对象，确保模拟过程不会影响原游戏状态。
# from copy import deepcopy

def monte_carlo_move(game, num_simulations=100):
    """
    函数解释：
        这个script是一个经典的蒙特卡洛方法 (Monte Carlo Simulation, MCS)
        使用此方法 通过大量模拟 为每一个ai回合选择最佳动作 无需模型训练
    目的：
        通过随机模拟对弈来评估每个动作的胜率，从而选择最佳动作。
        评估 “当前这一轮的每一个可能动作”，来决定“下一步应该怎么走”。
    参数：
        game: 当前 MorpionGame 实例
        num_simulations: 每个动作模拟多少局（默认 100 次），次数越大越聪明，但是会越慢。
        若之后用到函数的时候有新的参数传进来，则会使用新的函数进行训练。
    返回：
        最优动作 (i, j)
    """
    valid_moves = game.get_valid_moves()
    # 胜率最高的动作
    best_moves = []
    # 胜率最高的动作的胜率
    best_win_rate = -1

    # 遍历每个候选动作，逐个评估
    for move in valid_moves:
        # 统计当前动作的胜率
        win_count = 0

        # 对每个动作，模拟 num_simulations 局随机对弈
        for _ in range(num_simulations):
            # 每次模拟都创建当前游戏的副本
            simulation_game = game.clone()
            # 模拟当前动作
            simulation_game.make_move(move)  
            """
                mcs_ai只负责决定“第一步走哪儿”，后面就全靠随机模拟
            """
            # 自动随机对弈 随机模拟直到游戏结束
            while not simulation_game.is_terminal():
                # 获取当前玩家能走哪些位置
                legal_moves = simulation_game.get_valid_moves()
                # 从合法动作中随机选择一个动作
                random_move = random.choice(legal_moves)
                # 执行这个随机动作，执行后切换player(在make_move中已经定义好了)
                simulation_game.make_move(random_move)

            # 判断模拟结果
            winner = simulation_game.check_winner()
            if winner == game.current_player:  # 胜利
                win_count += 1
            elif winner == 0:  # 平局算半胜
                win_count += 0.5

        win_rate = win_count / num_simulations

        if win_rate > best_win_rate:
            best_win_rate = win_rate
            best_moves = [move]
        elif win_rate == best_win_rate:
            best_moves.append(move)

    # 如果有多个动作胜率并列第一，AI 会从中随机选一个，更自然、更公平
    return random.choice(best_moves)