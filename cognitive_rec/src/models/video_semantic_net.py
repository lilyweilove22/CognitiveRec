"""
video_semantic_net.py
=====================
VideoSemanticNet: 可训练的神经网络语义特征提取器。

替代 LLM 提取的 10 维语义特征，输入为预计算的 64 维视频 dense embedding，
输出为 10 维语义特征。该网络参数在 RL 训练中通过梯度联合更新。

设计：
  - 输入: video_dense_feat (64-dim), 来自 VideoFeatureEncoder
  - 输出: semantic_feats (10-dim) ∈ [0, 1]
  - 结构: 2 层 MLP + Sigmoid 约束到 [0,1]
  - 初始化: 用统计特征构造的伪语义作为 warmup 目标（可选 fine-tune）
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class VideoSemanticNet(nn.Module):
    """
    可训练的视频语义特征提取器。

    用法:
      1. 初始化时用统计特征做 weight initialization warmup（可选）
      2. RL 训练时与 state encoder、Actor、Critic 联合梯度更新
      3. 梯度路径: RL losses → state → semantic → VideoSemanticNet params
    """

    def __init__(self, input_dim: int = 64, semantic_dim: int = 10,
                 hidden_dim: int = 32, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, semantic_dim),
            nn.Sigmoid(),  # 约束到 [0, 1]，与原始语义特征范围一致
        )

    def forward(self, video_dense_feat: torch.Tensor) -> torch.Tensor:
        # Replace NaN/Inf with 0 to prevent gradient explosion
        video_dense_feat = torch.nan_to_num(video_dense_feat, nan=0.0, posinf=1.0, neginf=-1.0)
        return self.net(video_dense_feat)

    def init_from_statistical(
        self,
        video_dense_table: dict,  # video_id → np.ndarray (64,)
        video_stat_table: dict,   # video_id → {entropy, intrinsic_value, show_cnt, play_cnt, ...}
        num_videos: int,
        device: str = 'cpu',
    ):
        """
        用统计特征构造的伪语义初始化网络权重，加速收敛。
        训练少量 epoch 后切换到 RL 联合训练。
        """
        # 采样一批视频用于初始化
        import random
        vids = list(video_dense_table.keys())[:min(5000, len(video_dense_table))]
        if len(vids) < 100:
            return

        X, Y = [], []
        for vid in vids:
            dense = video_dense_table.get(vid)
            if dense is None: continue
            stat = video_stat_table.get(vid, {})
            pseudo = _build_pseudo_semantic(stat)
            X.append(dense)
            Y.append(pseudo)

        if not X: return
        X_t = torch.FloatTensor(np.stack(X)).to(device)
        Y_t = torch.FloatTensor(np.stack(Y)).to(device)

        # 短暂预训练（MSE against pseudo-semantic）
        opt = torch.optim.Adam(self.parameters(), lr=1e-3)
        self.train()
        for _ in range(200):
            pred = self.forward(X_t)
            loss = nn.functional.mse_loss(pred, Y_t)
            opt.zero_grad(); loss.backward(); opt.step()
        self.eval()
        print(f"  [VideoSemanticNet] Initialized from {len(vids)} video stats (final MSE={loss.item():.4f})")


def _build_pseudo_semantic(stat: dict) -> np.ndarray:
    """
    从视频统计特征构造 10 维伪语义（用于网络初始化 warmup）。
    所有维度归一化到 [0, 1]。
    """
    entropy = stat.get('entropy_total', 0.5)
    intrinsic = stat.get('intrinsic_value', 0.5)
    show = max(stat.get('show_cnt', 1), 1)
    play_rate = min(stat.get('play_cnt', 0) / show, 1.0)
    like_rate = min(stat.get('like_cnt', 0) / show, 1.0)
    comment_rate = min(stat.get('comment_cnt', 0) / show, 1.0)
    follow_rate = min(stat.get('follow_cnt', 0) / show, 1.0)
    share_rate = min(stat.get('share_cnt', 0) / show, 1.0)
    long_view_rate = stat.get('long_view_rate', 0.5)
    complete_rate = min(stat.get('complete_play_cnt', stat.get('play_cnt', 1)) / max(stat.get('play_cnt', 1), 1), 1.0)
    hate_rate = min(stat.get('report_cnt', 0) / show, 1.0)
    duration_norm = min(np.log1p(stat.get('video_duration', 10000)) / np.log1p(100000), 1.0)

    vec = np.zeros(10, dtype=np.float32)
    vec[0] = 0.5 * complete_rate + 0.5 * long_view_rate                       # knowledge
    vec[1] = 0.5 * follow_rate + 0.4 * intrinsic + 0.1 * play_rate           # practical
    vec[2] = 0.6 * like_rate + 0.4 * comment_rate                             # emotional
    vec[3] = 0.6 * intrinsic + 0.4 * duration_norm                            # aesthetic
    vec[4] = 0.5 * comment_rate + 0.5 * share_rate                            # social
    vec[5] = 0.6 * play_rate + 0.4 * long_view_rate                           # entertainment
    vec[6] = 0.7 * entropy + 0.3 * intrinsic                                  # novelty
    vec[7] = 0.4 * duration_norm + 0.3 * (1 - play_rate) + 0.3 * entropy     # cognitive_load
    vec[8] = 0.5 * hate_rate + 0.3 * (1 - like_rate) + 0.2 * entropy         # affective_load
    vec[9] = 0.5 * duration_norm + 0.3 * complete_rate + 0.2 * entropy        # narrative_complexity
    return np.clip(vec, 0.0, 1.0)
