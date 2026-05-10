"""
state_encoder.py
================
Transformer 状态编码器，参考 SASRec 架构。

核心逻辑：
  输入：用户历史 N 个视频的 Embedding
        = Item Embedding + 视频高维 dense 特征
        + 用户特征（人口统计 + onehot → user embedding）
  编码：单向 Transformer Encoder（因果 mask → 只看左侧历史）
        + 用户特征门控调制
  输出：U_trans（用户时序表征，经门控调制）
  最终 State：s_t = concat(U_trans, E_rolling, user_emb)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """标准正弦位置编码（SASRec 用可学习位置编码，这里兼容两种）。"""

    def __init__(self, d_model: int, max_len: int = 200, learnable: bool = True):
        super().__init__()
        if learnable:
            self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        else:
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len).unsqueeze(1).float()
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerStateEncoder(nn.Module):
    """
    基于 SASRec 的单向 Transformer 状态编码器。

    输入构造：
      每个历史视频 i 的表征 = ItemEmb(video_id_i) + FeatureProj(video_dense_feat_i)

    编码过程：
      1. Embedding: x_i = ItemEmb(video_id_i) + PosEnc(i) + FeatureProj(video_feat_i)
      2. Transformer: 使用因果 mask（只能看到当前及之前的位置）
      3. 取最后一个有效位置的输出作为 U_trans
      4. 用户特征门控：用 user_emb 调制 U_trans

    最终状态：
      s_t = concat(gate(U_trans, user_emb), E_rolling, user_emb) ∈ R^(d_model + 1 + user_emb_dim)
    """

    def __init__(
        self,
        num_items: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 50,
        video_feat_dim: int = 64,
        semantic_dim: int = 10,
        use_positional: bool = True,
        use_user_features: bool = True,
        user_emb_dim: int = 32,
        demographic_dim: int = 12,
        onehot_dim: int = 18,
        behavior_dim: int = 7,
    ):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.video_feat_dim = video_feat_dim
        self.semantic_dim = semantic_dim
        self.use_user_features = use_user_features
        self.user_emb_dim = user_emb_dim
        self.behavior_dim = behavior_dim
        self.content_dim = 16  # P4: learnable last-item content projection

        self.item_embedding = nn.Embedding(num_items, d_model, padding_idx=0)
        # P4: last valid history item content → compact projection
        self.content_proj = nn.Sequential(
            nn.Linear(video_feat_dim, self.content_dim),
            nn.LayerNorm(self.content_dim),
            nn.Tanh(),
        )

        proj_dim = max(d_model // 2, 32)
        self.video_feat_proj = nn.Sequential(
            nn.Linear(video_feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, d_model),
        )

        # 行为类型 token（DIEN 思路）：
        # 每个历史 token 携带其反馈（is_click, like, follow, comment, forward, long_view, play_ratio）
        # 投影到 d_model 后与 item_emb / video_feat_emb 相加。
        # 默认初始化为零，使 behavior 信号在训练初期不主导 embedding。
        self.behavior_proj = nn.Linear(behavior_dim, d_model)
        nn.init.zeros_(self.behavior_proj.weight)
        nn.init.zeros_(self.behavior_proj.bias)

        # ── 位置编码 ───────────────────────────────────────────
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, learnable=True) \
            if use_positional else None

        # ── LayerNorm + Dropout（Embedding 后） ────────────────
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_layer_norm = nn.LayerNorm(d_model)

        # ── Transformer Encoder Layers ──────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,       # 输入 shape: (B, N, d_model)
            norm_first=True,        # Pre-LN（更稳定）
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        # ── 用户特征编码 ─────────────────────────────────────
        if use_user_features:
            from cognitive_rec.src.data.user_encoder import UserFeatureEncoder
            self.user_encoder = UserFeatureEncoder(
                demographic_dim=demographic_dim,
                onehot_dim=onehot_dim,
                user_emb_dim=user_emb_dim,
                hidden_dim=64,
                dropout=dropout,
            )
            # 门控：user_emb 调制 U_trans
            self.user_gate = nn.Sequential(
                nn.Linear(user_emb_dim, d_model),
                nn.Sigmoid(),
            )
            # Target Attention（DIN 风格）：把 user_emb 当 query，对历史隐状态做 cross-attention，
            # 产出用户条件化的序列摘要 u_attn ∈ R^d_model，与 u_trans 并列拼入 state。
            self.user_query_proj = nn.Linear(user_emb_dim, d_model)
            self.user_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=max(1, n_heads // 2),
                dropout=dropout, batch_first=True,
            )
            self.user_attn_norm = nn.LayerNorm(d_model)
            # 学习式 attention pool：用一个全局 query token 对历史 hidden 做注意力汇聚
            # 比"取最后一个位置"更鲁棒（关键 token 可能在序列中段）
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.pool_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=max(1, n_heads // 2),
                dropout=dropout, batch_first=True,
            )
            self.pool_norm = nn.LayerNorm(d_model)
            # state = [u_trans | u_attn | u_pool | content_last | e_rolling | user_emb]
            self.state_dim = d_model + d_model + d_model + self.content_dim + 1 + user_emb_dim
        else:
            self.state_dim = d_model + self.content_dim + 1

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化。"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # padding_idx=0 的 item embedding 必须保持零向量，否则 padding 会污染
        # 注意力计算与 last_valid_idx gather 的语义。Xavier 会重写第 0 行，需手动复位。
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        生成因果 mask（上三角为 True 表示遮蔽），使位置 i 只能看到 <=i 的位置。
        使用 bool 类型与 padding mask 保持一致，避免 eval 模式 fast-path NaN。
        Shape: (seq_len, seq_len)
        """
        return torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(
        self,
        history_video_ids: torch.LongTensor,
        history_mask: torch.FloatTensor,
        history_video_feats: torch.FloatTensor,
        e_rolling: torch.FloatTensor,
        target_semantic_feats: Optional[torch.FloatTensor] = None,
        user_demographic: Optional[torch.FloatTensor] = None,
        user_onehot: Optional[torch.FloatTensor] = None,
        history_behaviors: Optional[torch.FloatTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码用户状态。

        Args:
            history_video_ids    : (B, N) 历史视频 ID 序列
            history_mask         : (B, N) 有效位置 mask
            history_video_feats  : (B, N, 64) 历史视频高维 dense 特征
            e_rolling            : (B, 1) 当前滑动平均熵
            target_semantic_feats: (B, semantic_dim) 目标视频语义特征
            user_demographic     : (B, demo_dim) 用户人口统计特征
            user_onehot          : (B, onehot_dim) 用户 one-hot 特征
            history_behaviors    : (B, N, behavior_dim) 历史行为反馈（可选；缺省视为零）

        Returns:
            state  : (B, state_dim) 最终状态
            u_trans: (B, d_model)   用户时序表征
        """
        B, N = history_video_ids.shape
        device = history_video_ids.device

        item_emb = self.item_embedding(history_video_ids)
        video_feat_emb = self.video_feat_proj(history_video_feats)
        x = item_emb + video_feat_emb

        if history_behaviors is not None:
            # mask 掉 padding 位置的 behavior（padding 处反馈无意义）
            beh = history_behaviors * history_mask.unsqueeze(-1)
            x = x + self.behavior_proj(beh)

        # 位置编码
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)

        x = self.emb_layer_norm(x)
        x = self.emb_dropout(x)

        # ── 2. Causal mask ─────────────────────────────────────
        # 不使用 src_key_padding_mask：左侧 padding + causal mask 会导致首位置
        # 全部 key 被遮蔽，softmax 产生 NaN。padding 位置的 item embedding 为
        # 零（padding_idx=0），最终通过 gather(last_valid_idx) 仅提取有效位置。
        causal_mask = self._generate_causal_mask(N, device)  # (N, N)

        # ── 3. Transformer 编码 ────────────────────────────────
        hidden = self.transformer(x, mask=causal_mask)

        # ── 5. 提取 U_trans：取最后一个有效位置的输出 ─────────
        last_valid_idx = history_mask.sum(dim=1).long() - 1  # (B,)
        last_valid_idx = last_valid_idx.clamp(min=0)

        u_trans = hidden.gather(
            1,
            last_valid_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.d_model)
        ).squeeze(1)

        # ── 6. Last valid item content (P4: learnable) ───────
        last_content = hidden.gather(
            1, last_valid_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.d_model)
        ).squeeze(1)
        # Use video feature at last valid position
        last_video_feat = history_video_feats.gather(
            1, last_valid_idx.view(B, 1, 1).expand(-1, 1, self.video_feat_dim)
        ).squeeze(1)
        content_last = self.content_proj(last_video_feat)  # (B, 16)

        # ── 7. 用户特征集成 ──────────────────────────────────
        if self.use_user_features and user_demographic is not None and user_onehot is not None:
            user_emb = self.user_encoder(user_demographic, user_onehot)
            gate = self.user_gate(user_emb)
            u_trans = u_trans * gate

            # Target Attention：user_emb → query，对历史隐状态 hidden 做 cross-attention。
            # 让用户画像主动从历史中”挑”相关的 token，DIN 风格。
            q = self.user_query_proj(user_emb).unsqueeze(1)  # (B, 1, d_model)
            # padding 位置（mask=0）应被忽略；MHA 的 key_padding_mask=True 表示忽略
            kp_mask = (history_mask < 0.5)                    # (B, N)
            # 防御：若某行整段全 padding，强制把第一个位置变可见，避免 softmax 全屏蔽 → NaN
            all_pad_rows = kp_mask.all(dim=1)
            if all_pad_rows.any():
                kp_mask = kp_mask.clone()
                kp_mask[all_pad_rows, 0] = False
            u_attn, _ = self.user_attn(q, hidden, hidden, key_padding_mask=kp_mask)
            u_attn = self.user_attn_norm(u_attn.squeeze(1))    # (B, d_model)

            # Pool-Attention（替代取最后位置的硬选择）：可学习的 global query
            # 对 hidden 做注意力汇聚 → 关键 token 可能在序列中段，比硬取末位鲁棒
            pool_q = self.pool_query.expand(B, 1, self.d_model)
            u_pool, _ = self.pool_attn(pool_q, hidden, hidden, key_padding_mask=kp_mask)
            u_pool = self.pool_norm(u_pool.squeeze(1))         # (B, d_model)

            # s_t = [U_trans | U_attn | U_pool | content_last | E_rolling | user_emb]
            state = torch.cat([u_trans, u_attn, u_pool, content_last, e_rolling, user_emb], dim=-1)
        else:
            state = torch.cat([u_trans, content_last, e_rolling], dim=-1)

        return state, u_trans

    def get_item_embedding(self, video_ids: torch.LongTensor) -> torch.Tensor:
        """获取物品 embedding（用于下游推荐打分）。"""
        return self.item_embedding(video_ids)

    def get_video_feat_proj(self, video_feats: torch.FloatTensor) -> torch.Tensor:
        """获取视频高维特征的投影（用于下游推荐打分）。"""
        return self.video_feat_proj(video_feats)
