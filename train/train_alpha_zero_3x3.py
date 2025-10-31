# train_alpha_zero.py —— 3×3 AlphaZero 训练版
import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 把 projet_morpion 根目录加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ✅ 改这里：从新的 3x3 模型文件导入
from ai.alpha_model_3x3 import AlphaZeroNet
from ai.self_play import play_self_game

# ===== 固定到 3×3 =====
BOARD_SIZE = (3, 3)
ACTION_DIM = BOARD_SIZE[0] * BOARD_SIZE[1]  # = 9
WIN_LENGTH = 3  # 若自博弈脚本需要，可传进去；此处仅做记录

# ===== 训练超参（3×3足够小，别太大）=====
NUM_SELF_PLAY_GAMES   = 300     # 每轮自我博弈局数
EPOCHS_PER_TRAINING   = 20      # 每轮训练轮数
BATCH_SIZE            = 64
REPLAY_BUFFER_SIZE    = 20000
LR                    = 1e-3    # 3×3 可稍大点
TOTAL_ITERATIONS      = 100
SAVE_EVERY            = 10
WEIGHT_DECAY          = 1e-4
GRAD_CLIP_NORM        = 1.0
SEED                  = 42

# ===== 设备 & 随机种子 =====
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoched(model, data, optimizer):
    """
    data: list of (state, pi, z)
      - state: 3x3 numpy 数组（值 ∈ {-1,0,1}），我们会堆成 [B,1,3,3]
      - pi: 长度=9 的概率分布（target policy）
      - z : 标量 ∈ {-1,0,1}
    """
    model.train()
    losses = []

    # 预先张量化，减少循环中开销
    states = torch.tensor([s for s, _, _ in data], dtype=torch.float32, device=device)  # [N, 3, 3]
    states = states.unsqueeze(1)  # [N, 1, 3, 3]
    pis    = torch.tensor([p for _, p, _ in data], dtype=torch.float32, device=device)  # [N, 9]
    zs     = torch.tensor([z for _, _, z in data], dtype=torch.float32, device=device).unsqueeze(1)  # [N,1]

    N = states.size(0)
    idx = np.arange(N)

    for _ in range(EPOCHS_PER_TRAINING):
        np.random.shuffle(idx)
        for i in range(0, N, BATCH_SIZE):
            batch_idx = idx[i:i+BATCH_SIZE]
            s = states[batch_idx]  # [B,1,3,3]
            p = pis[batch_idx]     # [B,9]
            z = zs[batch_idx]      # [B,1]

            optimizer.zero_grad()

            policy_logits, values = model(s)  # logits: [B,9], values: [B,1]

            # 价值损失
            value_loss = nn.MSELoss()(values, z)

            # 策略损失：-π^T log softmax(logits)  等价于 KL(π || p)
            logp = torch.log_softmax(policy_logits, dim=1)
            policy_loss = -(p * logp).sum(dim=1).mean()

            loss = value_loss + policy_loss

            loss.backward()
            if GRAD_CLIP_NORM is not None:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            losses.append(loss.item())

    return float(np.mean(losses)) if losses else 0.0


def main():
    # === 构建 3×3 的 AlphaZeroNet（策略头输出 9 维）===
    model = AlphaZeroNet(board_size=BOARD_SIZE, action_dim=ACTION_DIM).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    replay_buffer = []

    for iteration in range(1, TOTAL_ITERATIONS + 1):
        print(f"\n=== Iteration {iteration} (3x3) ===")

        # 1) 自我博弈收集数据
        #    确保 play_self_game 使用 3×3 环境，并返回 (state[3x3], pi[9], z)
        #    若你的 self_play 支持传参，可改为：play_self_game(model, simulations=80, board_size=BOARD_SIZE)
        all_data = []
        for _ in range(NUM_SELF_PLAY_GAMES):
            game_data = play_self_game(model, simulations=80)
            # 保险：过滤维度不对的数据（避免旧缓存或异常样本）
            for (s, p, z) in game_data:
                if np.asarray(s).shape == (3, 3) and len(p) == ACTION_DIM:
                    all_data.append((s, p, z))

        # 2) 更新经验池（只保留最新 REPLAY_BUFFER_SIZE 个）
        replay_buffer.extend(all_data)
        if len(replay_buffer) > REPLAY_BUFFER_SIZE:
            replay_buffer = replay_buffer[-REPLAY_BUFFER_SIZE:]

        # 3) 训练
        if len(replay_buffer) == 0:
            print("警告：经验池为空，跳过本轮训练。")
            continue

        avg_loss = train_epoched(model, replay_buffer, optimizer)
        print(f"平均 Loss : {avg_loss:.4f}，样本数 : {len(replay_buffer)}")

        # 4) 定期保存
        if iteration % SAVE_EVERY == 0 or iteration == TOTAL_ITERATIONS:
            ckpt = {
                "state_dict": model.state_dict(),
                "board_size": BOARD_SIZE,
                "action_dim": ACTION_DIM,
                "win_length": WIN_LENGTH,
                "iteration": iteration,
                "replay_size": len(replay_buffer),
                "lr": LR,
            }
            filename = f"model_3x3_iter{iteration}.pt"
            torch.save(ckpt, filename)
            print(f"模型已保存：{filename}")


if __name__ == "__main__":
    main()
