"""
user_encoder.py
================
用户特征编码器模块。

功能：
  1. 加载和预处理用户特征（user_features_1k.csv）
  2. 编码用户人口统计特征（活跃度、粉丝数、注册天数等）
  3. 编码用户行为特征（交互统计）
  4. 构建用户画像向量用于状态表示

用户特征维度：
  - 人口统计特征（8维）：活跃度、是否低活跃期、是否主播、是否视频作者、关注数、粉丝数、朋友数、注册天数
  - 加密特征（18维 one-hot 编码）：onehot_feat0 ~ onehot_feat17
"""

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────
# 用户特征列定义
# ─────────────────────────────────────────────────────────────────

# 人口统计特征（数值型）
DEMOGRAPHIC_NUMERIC_COLS = [
    'follow_user_num',    # 关注数
    'fans_user_num',      # 粉丝数
    'friend_user_num',    # 朋友数
    'register_days',       # 注册天数
]

# 人口统计特征（类别型）
DEMOGRAPHIC_CATEGORICAL_COLS = [
    'user_active_degree',      # 活跃度等级
    'follow_user_num_range',   # 关注数区间
    'fans_user_num_range',     # 粉丝数区间
    'friend_user_num_range',   # 朋友数区间
    'register_days_range',     # 注册天数区间
]

# 二值特征
BINARY_COLS = [
    'is_lowactive_period',    # 是否低活跃期
    'is_live_streamer',       # 是否主播
    'is_video_author',        # 是否视频作者
]

# One-hot 加密特征
ONEHOT_COLS = [
    f'onehot_feat{i}' for i in range(18)
]

# 所有数值特征
NUMERIC_COLS = DEMOGRAPHIC_NUMERIC_COLS + BINARY_COLS

# 类别特征映射（用于有序编码）
CATEGORY_MAPPINGS = {
    'user_active_degree': {
        'UNKNOWN': 0,
        'low_active': 1,
        'middle_active': 2,
        'high_active': 3,
        'full_active': 4,
        '2_14_day_new': 5,  # 新用户
    },
    'follow_user_num_range': {
        '0': 0,
        '(0,10]': 1,
        '(10,50]': 2,
        '(50,100]': 3,
        '(100,150]': 4,
        '(150,250]': 5,
        '(250,500]': 6,
        '500+': 7,
    },
    'fans_user_num_range': {
        '0': 0,
        '[1,10)': 1,
        '[10,100)': 2,
        '[100,1k)': 3,
        '[1k,5k)': 4,
        '[5k,1w)': 5,
        '[1w,10w)': 6,
        '10w+': 7,
    },
    'friend_user_num_range': {
        '0': 0,
        '[1,5)': 1,
        '[5,30)': 2,
        '[30,60)': 3,
        '[60,120)': 4,
        '[120,250)': 5,
        '250+': 6,
    },
    'register_days_range': {
        '15-30': 1,
        '31-60': 2,
        '61-90': 3,
        '91-180': 4,
        '181-365': 5,
        '366-730': 6,
        '730+': 7,
    },
}


def load_user_features(data_dir: str) -> pd.DataFrame:
    """加载用户特征文件。"""
    data_dir = Path(data_dir)
    for fname in ['user_features_1k.csv', 'user_features.csv']:
        path = data_dir / fname
        if path.exists():
            df = pd.read_csv(path)
            # 确保有 user_id 列
            if 'user_id' in df.columns:
                return df
    return pd.DataFrame()


def preprocess_user_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    预处理用户特征。

    处理内容：
      1. 数值特征：log 变换 + 标准化
      2. 类别特征：有序编码
      3. 二值特征：转为 0/1
      4. One-hot 特征：保持原值
    """
    if df.empty:
        return df

    df = df.copy()

    # 1. 数值特征 log 变换
    for col in DEMOGRAPHIC_NUMERIC_COLS:
        if col in df.columns:
            df[col] = np.log1p(df[col].fillna(0))

    # 2. 类别特征有序编码
    for col, mapping in CATEGORY_MAPPINGS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(float)

    # 3. 二值特征
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(float)

    # 4. 数值特征标准化
    for col in DEMOGRAPHIC_NUMERIC_COLS + list(CATEGORY_MAPPINGS.keys()) + BINARY_COLS:
        if col in df.columns:
            mean = df[col].mean()
            std = df[col].std() + 1e-8
            df[col] = (df[col] - mean) / std

    # 5. One-hot 特征 NaN 填充（避免 NaN 传播至网络）
    for col in ONEHOT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(float)

    return df


class UserFeatureEncoder(nn.Module):
    """
    用户特征编码器。

    输入：
      - demographic_feats: (B, D_demo) 人口统计特征
      - onehot_feats: (B, 18) one-hot 加密特征

    输出：
      - user_embedding: (B, user_emb_dim) 用户表征向量
    """

    def __init__(
        self,
        demographic_dim: int,
        onehot_dim: int = 18,
        user_emb_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.demographic_dim = demographic_dim
        self.onehot_dim = onehot_dim

        # 人口统计特征编码
        self.demographic_net = nn.Sequential(
            nn.Linear(demographic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # One-hot 特征编码（高维稀疏 → 低维稠密）
        self.onehot_net = nn.Sequential(
            nn.Linear(onehot_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )

        # 融合层
        fusion_dim = hidden_dim + hidden_dim // 2
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_dim, user_emb_dim),
            nn.LayerNorm(user_emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        demographic_feats: torch.Tensor,
        onehot_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            demographic_feats: (B, demographic_dim)
            onehot_feats: (B, 18)

        Returns:
            user_embedding: (B, user_emb_dim)
        """
        demo_emb = self.demographic_net(demographic_feats)
        onehot_emb = self.onehot_net(onehot_feats)

        fused = torch.cat([demo_emb, onehot_emb], dim=-1)
        user_embedding = self.fusion_net(fused)
        return user_embedding


def build_user_feature_table(
    user_df: pd.DataFrame,
) -> Tuple[Dict[int, np.ndarray], int, int]:
    """
    构建用户特征查找表。

    Returns:
        user_feat_table: user_id -> feature vector
        demographic_dim: 人口统计特征维度
        onehot_dim: one-hot 特征维度
    """
    if user_df.empty:
        return {}, 0, 18

    # 预处理
    df = preprocess_user_features(user_df)

    # 确定列
    demographic_cols = [c for c in DEMOGRAPHIC_NUMERIC_COLS + list(CATEGORY_MAPPINGS.keys()) + BINARY_COLS if c in df.columns]
    onehot_cols = [c for c in ONEHOT_COLS if c in df.columns]

    demographic_dim = len(demographic_cols)
    onehot_dim = len(onehot_cols)

    # 构建查找表
    user_feat_table: Dict[int, np.ndarray] = {}
    for _, row in df.iterrows():
        uid = int(row['user_id'])
        demo_vec = row[demographic_cols].values.astype(np.float32) if demographic_cols else np.zeros(0, dtype=np.float32)
        onehot_vec = row[onehot_cols].values.astype(np.float32) if onehot_cols else np.zeros(onehot_dim, dtype=np.float32)
        user_feat_table[uid] = np.concatenate([demo_vec, onehot_vec])

    return user_feat_table, demographic_dim, onehot_dim


def compute_user_behavior_stats(
    logs_df: pd.DataFrame,
    user_feat_table: Dict[int, np.ndarray],
) -> Dict[int, Dict[str, float]]:
    """
    从交互日志计算用户行为统计特征。

    这些特征反映用户的：
      1. 活跃度：交互频率、视频数
      2. 参与深度：平均观看时长、完播率
      3. 互动倾向：点赞/评论/分享率

    Returns:
        user_behavior_stats: user_id -> {avg_watch_time, completion_rate, interaction_rate, ...}
    """
    if logs_df.empty:
        return {}

    stats = {}

    # 按用户分组计算
    for uid, group in logs_df.groupby('user_id'):
        n_interactions = len(group)

        # 观看统计
        avg_play_time = group['play_time_ms'].mean() if 'play_time_ms' in group.columns else 0
        avg_duration = group['duration_ms'].mean() if 'duration_ms' in group.columns else 1
        play_ratio = np.clip(avg_play_time / max(avg_duration, 1), 0, 1)

        # 完成率
        long_view_rate = group['long_view'].mean() if 'long_view' in group.columns else 0

        # 互动率
        interaction_cols = ['is_like', 'is_comment', 'is_follow', 'is_forward']
        interaction_rate = sum(group[col].mean() for col in interaction_cols if col in group.columns)

        # 点击率
        click_rate = group['is_click'].mean() if 'is_click' in group.columns else 0

        # 厌恶率
        hate_rate = group['is_hate'].mean() if 'is_hate' in group.columns else 0

        # 时间跨度（天）
        if 'time_ms' in group.columns:
            time_span = (group['time_ms'].max() - group['time_ms'].min()) / (1000 * 3600 * 24)
            daily_activity = n_interactions / max(time_span, 1)
        else:
            time_span = 0
            daily_activity = n_interactions

        stats[int(uid)] = {
            'n_interactions': n_interactions,
            'avg_play_time': avg_play_time / 1000,  # 转为秒
            'play_ratio': float(play_ratio),
            'long_view_rate': float(long_view_rate),
            'interaction_rate': float(interaction_rate),
            'click_rate': float(click_rate),
            'hate_rate': float(hate_rate),
            'time_span_days': float(time_span),
            'daily_activity': float(daily_activity),
        }

    return stats


class UserBehaviorEncoder(nn.Module):
    """
    用户行为统计特征编码器。

    输入：用户行为统计向量（从日志计算）
    输出：行为表征向量
    """

    def __init__(
        self,
        behavior_dim: int = 9,  # n_interactions, avg_play_time, play_ratio, long_view_rate, interaction_rate, click_rate, hate_rate, time_span_days, daily_activity
        emb_dim: int = 32,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.behavior_dim = behavior_dim

        self.net = nn.Sequential(
            nn.Linear(behavior_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, behavior_feats: torch.Tensor) -> torch.Tensor:
        """behavior_feats: (B, behavior_dim)"""
        return self.net(behavior_feats)


def build_user_behavior_table(
    logs_df: pd.DataFrame,
) -> Tuple[Dict[int, np.ndarray], int]:
    """构建用户行为特征表。"""
    if logs_df.empty:
        return {}, 9

    stats = compute_user_behavior_stats(logs_df, {})

    behavior_table: Dict[int, np.ndarray] = {}
    for uid, s in stats.items():
        vec = np.array([
            s['n_interactions'],
            s['avg_play_time'],
            s['play_ratio'],
            s['long_view_rate'],
            s['interaction_rate'],
            s['click_rate'],
            s['hate_rate'],
            s['time_span_days'],
            s['daily_activity'],
        ], dtype=np.float32)
        behavior_table[uid] = vec

    return behavior_table, len(vec)


def get_user_preference_vector(
    user_id: int,
    user_feat_table: Dict[int, np.ndarray],
    user_behavior_table: Dict[int, np.ndarray],
    demographic_cols: list,
) -> np.ndarray:
    """
    构建用户的综合偏好向量。

    结合静态用户特征和动态行为统计，
    用于个性化推荐。

    Returns:
        preference_vector: (user_pref_dim,) 用户偏好向量
    """
    user_feat = user_feat_table.get(user_id, np.zeros(len(demographic_cols) + 18, dtype=np.float32))
    behavior_feat = user_behavior_table.get(user_id, np.zeros(9, dtype=np.float32))

    # 行为特征的归一化
    # 活跃度归一化
    if behavior_feat[0] > 0:
        activity_level = np.log1p(behavior_feat[0]) / 10  # log scale
    else:
        activity_level = 0

    # 参与深度归一化
    engagement = (behavior_feat[2] + behavior_feat[3] + behavior_feat[4]) / 3

    # 构建偏好向量：活动水平 + 参与深度 + 静态特征的一部分
    preference_vector = np.concatenate([
        [activity_level, engagement],  # 2维行为偏好
        user_feat[:len(demographic_cols)],  # 人口统计特征
    ])

    return preference_vector.astype(np.float32)


# ─────────────────────────────────────────────────────────────────
# 用户认知能力估计
# ─────────────────────────────────────────────────────────────────

def estimate_user_cognitive_capacity(
    user_id: int,
    user_feat_table: Dict[int, np.ndarray],
    user_behavior_table: Dict[int, np.ndarray],
    demographic_cols: list,
) -> float:
    """
    估计用户的认知能力/容量。

    综合考虑：
      1. 注册时长（老用户可能更习惯平台）
      2. 活跃度（高活跃用户可能有更高的信息处理能力）
      3. 历史观看深度（高完播率用户可能更专注）

    Returns:
        cognitive_capacity: (0, 1) 归一化的认知容量估计
    """
    user_feat = user_feat_table.get(user_id, np.array([]))
    behavior_feat = user_behavior_table.get(user_id, np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]))

    # 从用户特征中提取注册天数（已在预处理中 log 化）
    register_idx = demographic_cols.index('register_days') if 'register_days' in demographic_cols else -1
    if register_idx >= 0 and register_idx < len(user_feat):
        register_days_norm = user_feat[register_idx]
    else:
        register_days_norm = 0

    # 从行为特征中提取活跃度和观看深度
    daily_activity = behavior_feat[8] if len(behavior_feat) > 8 else 0
    long_view_rate = behavior_feat[3] if len(behavior_feat) > 3 else 0
    play_ratio = behavior_feat[2] if len(behavior_feat) > 2 else 0

    # 综合估计
    # 注册时长贡献 30%，活跃度贡献 30%，观看深度贡献 40%
    cognitive_capacity = (
        0.30 * (register_days_norm / 3 + 0.5) +  # 归一化到 [0,1]
        0.30 * min(daily_activity / 50, 1.0) +    # 假设日活 50 为满
        0.40 * (long_view_rate + play_ratio) / 2   # 观看深度平均
    )

    return float(np.clip(cognitive_capacity, 0.1, 0.9))
