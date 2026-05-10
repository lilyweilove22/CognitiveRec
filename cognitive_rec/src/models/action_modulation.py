"""
action_modulation.py
====================
ActionModulationNet: 将 6 维 action 映射到 query embedding 空间，
实现 action 对 Top-K 排序的强耦合调制。

参考 FiLM (Feature-wise Linear Modulation) 和 DLRM 的做法：
  query = state_proj + action_modulation(action)
  score = query @ item_emb

这样 action 的每一维都直接参与 query 构造，而非弱耦合标量调制。
"""
import torch
import torch.nn as nn


class ActionModulationNet(nn.Module):
    """
    将 (B, action_dim) 映射到 (B, d_model)，使 action 能直接修改 retrieval query。
    """

    def __init__(self, action_dim: int = 64, d_model: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
            nn.Tanh(),  # [-1, 1] 约束, 与 state_proj 量纲一致
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        """action: (B, 6) → modulation: (B, d_model)"""
        return self.net(action)
