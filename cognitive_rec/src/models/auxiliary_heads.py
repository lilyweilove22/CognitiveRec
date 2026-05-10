"""
auxiliary_heads.py
==================
多任务辅助监督头：在 state representation 上加 BCE / MSE heads，
强化序列编码器对反馈信号的学习。

业界做法（MMoE / PLE / ESMM）：把多个反馈作为多任务损失，
而不是只在 reward 端做加权。

heads:
  - is_click:       BCE
  - is_like:        BCE
  - long_view:      BCE
  - play_progress:  MSE  (clip(play_time_ms / duration_ms, 0, 1.5) / 1.5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class MultiTaskHeads(nn.Module):
    """
    多任务监督头：4 个 task heads，共享 state，独立 Linear。

    用 uncertainty weighting (Kendall et al. 2018)：
      L_total = Σ (1/(2σ²) · L_i + log σ)
    """

    TASK_NAMES = ('is_click', 'is_like', 'long_view', 'play_progress')

    def __init__(self, state_dim: int, hidden_dim: int = 64,
                 use_uncertainty: bool = True):
        super().__init__()
        self.use_uncertainty = use_uncertainty

        # 共享投影 → 各任务独立头
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden_dim, 1) for name in self.TASK_NAMES
        })
        if use_uncertainty:
            # log σ²（每个任务一个）
            self.log_var = nn.Parameter(torch.zeros(len(self.TASK_NAMES)))

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(state)
        return {name: head(h).squeeze(-1) for name, head in self.heads.items()}

    def compute_loss(
        self,
        state: torch.Tensor,
        reward_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            {'mt_loss': scalar, 'mt_loss_<task>': per-task loss for logging}
        """
        device = state.device
        B = state.shape[0]
        preds = self.forward(state)

        # 构造 4 个 target
        targets = {
            'is_click':    reward_dict.get('is_click',    torch.zeros(B, device=device)),
            'is_like':     reward_dict.get('is_like',     torch.zeros(B, device=device)),
            'long_view':   reward_dict.get('long_view',   torch.zeros(B, device=device)),
        }
        # play_progress 由 play_time_ms / duration_ms 推
        play_ms = reward_dict.get('play_time_ms', torch.zeros(B, device=device))
        dur_ms = reward_dict.get('duration_ms', torch.full((B,), 1e4, device=device)).clamp(min=100.0)
        targets['play_progress'] = (play_ms / dur_ms).clamp(0.0, 1.5) / 1.5

        # 每任务 loss
        per_task_losses = {}
        # is_click / is_like / long_view 用 BCE-with-logits
        for name in ('is_click', 'is_like', 'long_view'):
            per_task_losses[name] = F.binary_cross_entropy_with_logits(
                preds[name], targets[name], reduction='mean',
            )
        # play_progress 用 MSE（先 sigmoid 把预测限制到 [0,1]）
        per_task_losses['play_progress'] = F.mse_loss(
            torch.sigmoid(preds['play_progress']), targets['play_progress'],
        )

        # 聚合
        if self.use_uncertainty:
            total = 0.0
            for i, name in enumerate(self.TASK_NAMES):
                lv = self.log_var[i]
                total = total + (torch.exp(-lv) * per_task_losses[name] + 0.5 * lv)
            mt_loss = total
        else:
            mt_loss = sum(per_task_losses.values())

        out = {'mt_loss': mt_loss}
        for name, l in per_task_losses.items():
            out[f'mt_loss_{name}'] = l.detach()
        return out
