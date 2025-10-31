import os, sys, random, numpy as np, torch, torch.nn.functional as F

# ====== 路径 ======
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ====== 环境（3x3）======
from game.morpion import MorpionGame

# ====== 各智能体依赖 ======
from ai.mcs_ai import monte_carlo_move               # MCS
from ai.mcts_ai import MCTS                          # 已适配 3x3（返回长度=9 的 π）
from ai.alpha_model_3x3 import AlphaZeroNet          # 3x3 AlphaZero 模型

# （可选）REINFORCE，如无权重会优雅降级
try:
    from ai.nn_supervise import MorpionNet
    RL_IMPORT_OK = True
except Exception:
    RL_IMPORT_OK = False

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BOARD = (3, 3)
ACTION_DIM = 9
GAMES_PER_PAIR = 50          # 每组 50 局
MCTS_SIM_AZ = 200            # AlphaZero 出手时的 MCTS 仿真数
MCTS_SIM_DUMMY = 2000        # Dummy MCTS 的仿真数
MCS_SIM = 400               # MCS 模拟次数

# --------- 小工具：通用 rows/cols ----------
def rows_cols(game: MorpionGame):
    r = getattr(game, "board_rows", None)
    c = getattr(game, "board_cols", None)
    if r is None or c is None:
        r, c = game.board.shape
    return r, c

# --------- Agent 基类 ----------
class Agent:
    name = "Agent"
    available = True
    def select_move(self, game: MorpionGame):
        raise NotImplementedError

# --------- Random（只作为列对手使用，不加入先手列表） ----------
class RandomAgent(Agent):
    name = "Random Player"
    def select_move(self, game):
        return random.choice(game.get_valid_moves())

# --------- MCS ----------
class MCSAgent(Agent):
    name = "MCS"
    def __init__(self, sims=MCS_SIM):
        self.sims = sims
    def select_move(self, game):
        return monte_carlo_move(game, num_simulations=self.sims)

# --------- MCTS（Dummy Net，不加载权重） ----------
class DummyNet(torch.nn.Module):
    def forward(self, x):
        b = x.shape[0]
        return torch.zeros(b, ACTION_DIM), torch.zeros(b, 1)

class MCTSAgent(Agent):
    name = "MCTS"
    def __init__(self, sims=MCTS_SIM_DUMMY, c_puct=1.0):
        self.mcts = MCTS(model=DummyNet(), simulations=sims, c_puct=c_puct)
    def select_move(self, game):
        pi = self.mcts.run(game)  # 长度 9
        r, c = rows_cols(game)
        best, bestp = None, -1.0
        for (i, j) in game.get_valid_moves():
            idx = i * c + j
            if pi[idx] > bestp:
                best, bestp = (i, j), pi[idx]
        return best

# --------- AlphaZero (3x3) ----------
class AlphaZeroAgent(Agent):
    name = "Simplified AlphaZero"
    def __init__(self, model_path="model_3x3_iter80.pt", sims=MCTS_SIM_AZ, device="cpu"):
        self.available = True
        self.device = torch.device(device)
        try:
            ckpt = torch.load(model_path, map_location=self.device)
            sd = ckpt.get("state_dict", ckpt)
            self.net = AlphaZeroNet(board_size=BOARD, action_dim=ACTION_DIM).to(self.device)
            self.net.load_state_dict(sd); self.net.eval()
            self.mcts = MCTS(model=self.net, simulations=sims, c_puct=1.0)
        except Exception as e:
            print(f"[WARN] AlphaZero 加载失败：{e}")
            self.available = False

    @torch.no_grad()
    def select_move(self, game):
        pi = self.mcts.run(game)  # 长度 9
        r, c = rows_cols(game)
        best, bestp = None, -1.0
        for (i, j) in game.get_valid_moves():
            idx = i * c + j
            if pi[idx] > bestp:
                best, bestp = (i, j), pi[idx]
        return best

# --------- Reinforcement Learning ----------
class ReinforceAgent(Agent):
    name = "Reinforcement Learning"
    def __init__(self,
                 path_first="policy_reinforce_player1_aiFirst.pt",
                 path_second="policy_reinforce_player2_aiSecond.pt"):
        self.available = False
        if not RL_IMPORT_OK:
            print("[WARN] RL 模型类未导入成功，将跳过 RL 选手。")
            return
        try:
            self.net_first  = MorpionNet()
            self.net_second = MorpionNet()
            self.net_first.load_state_dict(torch.load(path_first, map_location="cpu"))
            self.net_second.load_state_dict(torch.load(path_second, map_location="cpu"))
            self.net_first.eval(); self.net_second.eval()
            self.available = True
        except Exception as e:
            print(f"[WARN] RL 权重不可用：{e}")

    @torch.no_grad()
    def _pick(self, game, net):
        board = torch.tensor(game.get_flat_board(), dtype=torch.float32).unsqueeze(0)
        valid = torch.tensor(game.get_flat_valid_moves(), dtype=torch.float32).unsqueeze(0)
        logits = net(board)                         # [1,9]
        logits = logits + torch.log(valid + 1e-10)  # mask
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
        r, c = rows_cols(game)
        best, bestp = None, -1.0
        for (i, j) in game.get_valid_moves():
            idx = i * c + j
            if probs[idx] > bestp:
                best, bestp = (i, j), probs[idx]
        return best if best is not None else random.choice(game.get_valid_moves())

    def select_move(self, game):
        if not self.available:
            return RandomAgent().select_move(game)
        return self._pick(game, self.net_first if game.current_player == 1 else self.net_second)

# --------- 对战与联赛 ----------
def play_one_game(first: Agent, second: Agent) -> int:
    g = MorpionGame()  # 3x3
    while not g.is_terminal():
        mv = first.select_move(g) if g.current_player == 1 else second.select_move(g)
        g.make_move(mv)
    return g.check_winner()  # 1 / 0 / -1

def match(agentA: Agent, agentB: Agent, n=GAMES_PER_PAIR):
    wins = draws = losses = 0
    for k in range(n):
        # 偶数局 A 先手；奇数局 B 先手（结果翻回到 A 视角）
        res = play_one_game(agentA, agentB) if k % 2 == 0 else -play_one_game(agentB, agentA)
        if res == 1: wins += 1
        elif res == 0: draws += 1
        else: losses += 1
    # 胜率（按你的要求，仅胜局 / 总局数；若要计平=0.5，请改成 (wins+0.5*draws)/n）
    winrate = wins / n
    return wins, draws, losses, winrate

def main():
    # 左侧（先手）四位：不包含 Random
    agents = [
        MCSAgent(),                                           # MCS
        MCTSAgent(),                                          # MCTS
        AlphaZeroAgent("model_3x3_iter80.pt", sims=MCTS_SIM_AZ),  # Simplified AlphaZero
        ReinforceAgent(),                                     # Reinforcement Learning
    ]
    # 顶部（后手）= 上面四位 + Random
    opponents = agents + [RandomAgent()]

    headers = [a.name for a in opponents]

    # 结果矩阵：胜率%
    results = [["—" for _ in opponents] for __ in agents]

    # 逐对开打
    for i, A in enumerate(agents):
        for j, B in enumerate(opponents):
            if A.name == B.name:  # 自己对自己
                results[i][j] = "—"
                continue
            if hasattr(A, "available") and not getattr(A, "available"):
                results[i][j] = "—"; continue
            if hasattr(B, "available") and not getattr(B, "available"):
                results[i][j] = "—"; continue
            w, d, l, wr = match(A, B, GAMES_PER_PAIR)
            results[i][j] = f"{wr*100:.1f}%"

    # 打印表格
    col_w = 26
    print(f"\n胜率矩阵（3x3；左=先手，顶=后手；每组 {GAMES_PER_PAIR} 局；单元=胜率%）")
    print("".ljust(col_w) + "".join(h.ljust(col_w) for h in headers))
    for i, A in enumerate(agents):
        row = [A.name.ljust(col_w)]
        row += [str(results[i][j]).ljust(col_w) for j in range(len(opponents))]
        print("".join(row))

if __name__ == "__main__":
    main()
