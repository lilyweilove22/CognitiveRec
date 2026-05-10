"""
networks.py
===========
离线 RL 的网络组件：Actor、Critic、ASAPredictor、BehaviorCloning。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Actor(nn.Module):
    """
    确定性策略网络（P4: 64 维连续动作空间）。

    输入 s_t ∈ R^state_dim
    输出 a_t ∈ R^{action_dim}，每个维度 ∈ [-1, 1]
    动作直接参数化 retrieval query modification。
    """

    def __init__(self, state_dim: int, action_dim: int = 64,
                 hidden_dim: int = 128, n_ranking_dims: int = 64):
        super().__init__()
        self.n_ranking_dims = action_dim  # all dims are ranking
        self.n_control_dims = 0

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class Critic(nn.Module):
    """
    Twin Q-Network with Bilinear interaction.

    Q(s,a) = α · bilinear(s, a) + MLP([s, a])
    - bilinear 用 1/sqrt(state_dim*action_dim) 缩放，避免主导 MLP
    - 仅保留 LayerNorm（去掉 spectral_norm，避免双重容量截断）
    """

    def __init__(self, state_dim: int, action_dim: int = 6,
                 hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        input_dim = state_dim + action_dim

        self.bilinear = nn.Bilinear(state_dim, action_dim, 1)
        self.bilinear_scale = 1.0 / (state_dim * action_dim) ** 0.5

        def _make_net():
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(), nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(), nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1),
            )
        self.q1_net = _make_net()
        self.q2_net = _make_net()

    def _forward_one(self, net, state, action):
        mlp_out = net(torch.cat([state, action], dim=-1))
        bilinear_out = self.bilinear(state, action) * self.bilinear_scale
        return mlp_out + bilinear_out

    def forward(self, state: torch.Tensor, action: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._forward_one(self.q1_net, state, action), \
               self._forward_one(self.q2_net, state, action)

    def q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self._forward_one(self.q1_net, state, action)


class ASAPredictor(nn.Module):
    """
    ASA (Adjacent State Approximation) 预测器。

    ŝ_{t+1} = f_θ(s_t, a_t, r_t)
    用于离线 RL 中预测下一状态。
    """

    def __init__(self, state_dim: int, action_dim: int = 3,
                 hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                reward: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action, reward], dim=-1))


class BehaviorCloning(nn.Module):
    """
    Behavior Cloning 模块（P1：连续高斯似然版本）。

    对 logged action 直接拟合一个对角高斯分布 q(a|s) = N(μ(s), σ(s)²)，
    用 negative log-likelihood 作为 BC loss：
        NLL = Σ_d [ 0.5 ((a_d - μ_d) / σ_d)² + log σ_d ]

    优点：
      - 不依赖离散化粒度，loss 下界为 0（连续空间）
      - 输出可直接采样得到连续动作
      - 通过 tanh / sigmoid 约束输出范围与 logged 动作一致

    Ranking 维度（前 n_ranking_dims 维）∈ [-1, 1]，μ 用 tanh
    Control 维度（后 n_control_dims 维）∈ [0, 1]，μ 用 sigmoid
    """

    def __init__(self, state_dim: int, n_ranking_bins: int = 10,
                 n_control_bins: int = 5, n_ranking_dims: int = 3,
                 n_control_dims: int = 3, hidden_dim: int = 128,
                 log_std_min: float = -2.0, log_std_max: float = 0.5):
        super().__init__()
        # n_*_bins 保留参数以维持向后兼容（不再使用）
        self.n_ranking_dims = n_ranking_dims
        self.n_control_dims = n_control_dims
        self.action_dim = n_ranking_dims + n_control_dims
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # 输出 μ 与 log σ
        self.mean_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            state: (B, state_dim)
        Returns:
            mean: (B, action_dim) — 已应用 tanh/sigmoid 约束
            log_std: (B, action_dim) — 已 clamp
        """
        h = self.shared(state)
        raw_mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)

        # ranking dims ∈ [-1,1]，control dims ∈ [0,1]
        ranking_mean = torch.tanh(raw_mean[:, :self.n_ranking_dims])
        control_mean = torch.sigmoid(raw_mean[:, self.n_ranking_dims:])
        mean = torch.cat([ranking_mean, control_mean], dim=-1)
        return mean, log_std

    def calc_bc_loss(self, state: torch.Tensor,
                     logged_action: torch.Tensor,
                     reduction: str = 'mean') -> torch.Tensor:
        """
        计算 BC loss = NLL on squashed Gaussian (tanh/sigmoid 的雅可比修正)。

        - ranking 维度: a = tanh(u), p(a|s) = N(u; μ_u, σ²) · |1-tanh(u)²|⁻¹
        - control 维度: a = sigmoid(u), p(a|s) = N(u; μ_u, σ²) · |a(1-a)|⁻¹

        前向已对 mean 应用 squashing；这里用 atanh / logit 反向恢复 u，
        再加上对应的对数雅可比项。

        Args:
            reduction: 'mean' → 标量; 'none' → (B,) 每样本 NLL 求和。
                CRR advantage 加权要求 'none'。
        """
        h = self.shared(state)
        raw_mean = self.mean_head(h)                                    # μ_u
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        eps = 1e-6
        # 反向恢复 logged_action 在 squash 之前的值 u_logged
        rank_a = logged_action[:, :self.n_ranking_dims].clamp(-1 + eps, 1 - eps)
        ctrl_a = logged_action[:, self.n_ranking_dims:].clamp(eps, 1 - eps)
        rank_u = 0.5 * torch.log((1 + rank_a) / (1 - rank_a))           # atanh
        ctrl_u = torch.log(ctrl_a / (1 - ctrl_a))                        # logit

        u_logged = torch.cat([rank_u, ctrl_u], dim=-1)
        diff = (u_logged - raw_mean) / std
        gaussian_nll = 0.5 * (diff ** 2) + log_std                       # (B, action_dim)

        # 雅可比修正：log p(a) = log p(u) - log|da/du|
        # tanh: log|1 - tanh(u)²| = log(1 - a²)
        # sigmoid: log|a(1-a)|
        log_jac_rank = torch.log(1 - rank_a ** 2 + eps)                  # (B, n_ranking)
        log_jac_ctrl = torch.log(ctrl_a * (1 - ctrl_a) + eps)            # (B, n_control)
        log_jac = torch.cat([log_jac_rank, log_jac_ctrl], dim=-1)

        nll_per_dim = gaussian_nll + log_jac                             # +log_jac, 因为 NLL = -log p(a)
        nll_per_sample = nll_per_dim.sum(dim=-1)                         # (B,)

        if reduction == 'none':
            return nll_per_sample
        return nll_per_sample.mean()

    @torch.no_grad()
    def sample_action(self, state: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """供推理使用：返回均值或采样动作。"""
        mean, log_std = self.forward(state)
        if deterministic:
            return mean
        std = torch.exp(log_std)
        return mean + std * torch.randn_like(mean)
