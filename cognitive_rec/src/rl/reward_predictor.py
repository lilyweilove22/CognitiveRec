"""
reward_predictor.py
====================
反事实奖励模型 r̂(s, a)：用 logged (s, a, r) 拟合一个 (state, action) → reward 的
神经网络，用于 RL 训练时让 reward 真正依赖 action。

设计：
  - 输入: state (B, state_dim) 与 action (B, action_dim)
  - 输出: reward 标量 (B, 1)
  - 训练: MSE loss against logged reward
  - 用法: 预训练后冻结，Critic 训练时调用 r̂(s, a) 替代固定 logged reward
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class CounterfactualRewardModel(nn.Module):
    """
    反事实奖励预测器：r̂(s, a) ≈ E[r | s, a]。

    这个模型让 RL 训练时 reward 不再仅是数据中的 logged scalar，
    而是 (state, action) 的函数，从而 Actor 优化 Q(s, π(s)) 时，
    π 的微小变化能反映在 reward 上，提供真正的策略改进信号。
    """

    def __init__(self, state_dim: int, action_dim: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


def pretrain_reward_model(
    reward_model_cf: CounterfactualRewardModel,
    train_loader,
    state_encoder,
    reward_model,
    device: str,
    n_epochs: int = 2,
    reward_scale: float = 5.0,
    logger=None,
) -> Dict:
    """
    预训练反事实奖励模型：用 logged (state, logged_action) → logged_reward 监督。

    Args:
        reward_model_cf: 待训练的反事实模型
        train_loader: 训练数据
        state_encoder: 状态编码器（冻结使用）
        reward_model: 原始 reward 计算器
        device: 设备
        n_epochs: 预训练轮数
        reward_scale: reward 归一化系数
    Returns:
        训练曲线字典
    """
    from cognitive_rec.src.training.encode import encode_states_and_rewards

    optimizer = torch.optim.Adam(reward_model_cf.parameters(), lr=3e-4)
    history = []

    state_encoder.eval()
    reward_model_cf.train()

    for epoch in range(1, n_epochs + 1):
        total_loss, n = 0.0, 0
        for batch in train_loader:
            with torch.no_grad():
                state, _, reward, logged_act = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device,
                )
            target_reward = (reward * reward_scale).detach()  # (B, 1)

            pred_reward = reward_model_cf(state.detach(), logged_act.detach())
            loss = F.mse_loss(pred_reward, target_reward)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(reward_model_cf.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n += 1

        avg = total_loss / max(n, 1)
        record = {'epoch': epoch, 'mse_loss': avg}
        history.append(record)
        if logger is not None:
            logger.info(f"  [Reward CF Pretrain] Epoch {epoch}: mse={avg:.4f}")

    # 冻结
    for p in reward_model_cf.parameters():
        p.requires_grad = False
    reward_model_cf.eval()

    return {'history': history}
