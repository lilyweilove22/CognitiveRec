"""
video_content_tower.py
======================
VideoContentTower (改动 4): ID embedding + 统计特征 Learnable Gate 融合。

参考 YouTube DNN / DLRM 的多模态融合设计：
  content_emb = ContentEncoder(video_stats_52dim)  → 64-dim
  id_emb      = ItemEmbedding(video_id)              → 64-dim
  gate        = σ(W_g · [id_emb; content_emb])      → 64-dim
  fused       = gate ⊙ id_emb + (1 - gate) ⊙ content_emb

替代原来简单的 item_emb = Embedding(id) + FeatProj(stats)。
让模型自动学习何时依赖 ID（协同过滤）vs 内容（冷启动）。
"""
import torch
import torch.nn as nn


class VideoContentTower(nn.Module):
    """视频内容塔: 统计特征 → 内容 embedding + Gate 融合。"""

    def __init__(self, stat_dim: int = 52, d_model: int = 64,
                 hidden_dim: int = 128):
        super().__init__()
        # Content encoder: raw stats → content embedding
        self.content_encoder = nn.Sequential(
            nn.Linear(stat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Tanh(),
        )
        # Gate: [id_emb; content_emb] → 64-dim gate vector
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

    def forward(self, id_emb: torch.Tensor,
                stat_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            id_emb:     (B, d_model) 来自 ItemEmbedding
            stat_feats: (B, stat_dim) 原始 52 维统计特征
        Returns:
            fused: (B, d_model) 融合后的 video embedding
        """
        content_emb = self.content_encoder(stat_feats)
        gate_input = torch.cat([id_emb, content_emb], dim=-1)
        gate = self.gate(gate_input)  # (B, d_model)
        fused = gate * id_emb + (1.0 - gate) * content_emb
        return fused
