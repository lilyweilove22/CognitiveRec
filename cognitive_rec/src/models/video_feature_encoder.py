"""
video_feature_encoder.py
=======================
基于深度学习的视频特征编码器。

目标：
  - 输入 KuaiRand 的 statistic + basic 原始视频特征
  - 生成高维 dense video feature (默认 64 维)
  - 使用 shared trunk + 2 heads 输出：
      1. entropy_score
      2. intrinsic_value

设计：
  - 数值特征 -> 标准化 -> MLP
  - 类别特征(video_type/upload_type/music_type) -> embedding
  - 多值 tag -> embedding pooling
  - concat -> shared trunk -> dense feature
  - dense feature -> entropy/value 两个 head
"""

from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


NUMERIC_FEATURES = [
    'show_cnt', 'show_user_num', 'play_cnt', 'play_user_num', 'play_duration',
    'complete_play_cnt', 'complete_play_user_num', 'valid_play_cnt', 'valid_play_user_num',
    'long_time_play_cnt', 'long_time_play_user_num', 'short_time_play_cnt',
    'short_time_play_user_num', 'play_progress', 'comment_stay_duration', 'like_cnt',
    'like_user_num', 'click_like_cnt', 'double_click_cnt', 'cancel_like_cnt',
    'cancel_like_user_num', 'comment_cnt', 'comment_user_num', 'direct_comment_cnt',
    'reply_comment_cnt', 'delete_comment_cnt', 'delete_comment_user_num', 'comment_like_cnt',
    'comment_like_user_num', 'follow_cnt', 'follow_user_num', 'cancel_follow_cnt',
    'cancel_follow_user_num', 'share_cnt', 'share_user_num', 'download_cnt',
    'download_user_num', 'report_cnt', 'report_user_num', 'reduce_similar_cnt',
    'reduce_similar_user_num', 'collect_cnt', 'collect_user_num', 'cancel_collect_cnt',
    'cancel_collect_user_num', 'direct_comment_user_num', 'reply_comment_user_num',
    'share_all_cnt', 'share_all_user_num', 'outsite_share_all_cnt',
    'video_duration', 'server_width', 'server_height',
]

CATEGORICAL_FEATURES = ['video_type', 'upload_type', 'music_type']
TAG_FEATURE = 'tag'


def _safe_numeric(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col in df.columns:
        return df[col].fillna(default).to_numpy(dtype=np.float32)
    return np.full(len(df), default, dtype=np.float32)


def _safe_text(df: pd.DataFrame, col: str, default: str = 'UNK') -> pd.Series:
    if col in df.columns:
        return df[col].fillna(default).astype(str)
    return pd.Series([default] * len(df), index=df.index, dtype='object')


def build_video_raw_feature_table(
    stat_df: pd.DataFrame,
    basic_df: pd.DataFrame,
    max_tags_per_video: int = 8,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """构建原始视频特征表，并返回类别词表。"""
    merged = stat_df.merge(basic_df, on='video_id', how='left', suffixes=('', '_basic'))

    vocabularies: Dict[str, Dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        values = _safe_text(merged, col, 'UNK').unique().tolist()
        vocabularies[col] = {'UNK': 0}
        for idx, val in enumerate(sorted(v for v in values if v != 'UNK'), start=1):
            vocabularies[col][str(val)] = idx

    # tag 词表
    all_tags = set()
    tag_series = _safe_text(merged, TAG_FEATURE, '')
    for raw in tag_series.tolist():
        for tag in str(raw).split(','):
            tag = tag.strip()
            if tag:
                all_tags.add(tag)
    vocabularies[TAG_FEATURE] = {'PAD': 0, 'UNK': 1}
    for idx, tag in enumerate(sorted(all_tags), start=2):
        vocabularies[TAG_FEATURE][tag] = idx

    rows = []
    for row in merged.itertuples(index=False):
        item = {'video_id': int(getattr(row, 'video_id'))}

        for col in NUMERIC_FEATURES:
            item[col] = float(getattr(row, col, 0.0) if getattr(row, col, None) is not None else 0.0)

        for col in CATEGORICAL_FEATURES:
            val = str(getattr(row, col, 'UNK'))
            item[f'{col}_idx'] = vocabularies[col].get(val, 0)

        raw_tags = str(getattr(row, TAG_FEATURE, '') or '')
        tag_ids = []
        for tag in raw_tags.split(','):
            tag = tag.strip()
            if not tag:
                continue
            tag_ids.append(vocabularies[TAG_FEATURE].get(tag, 1))
        tag_ids = tag_ids[:max_tags_per_video]
        tag_mask = [1.0] * len(tag_ids)
        while len(tag_ids) < max_tags_per_video:
            tag_ids.append(0)
            tag_mask.append(0.0)
        item['tag_ids'] = tag_ids
        item['tag_mask'] = tag_mask
        rows.append(item)

    return pd.DataFrame(rows), vocabularies


class VideoFeatureEncoder(nn.Module):
    """共享 trunk + 2 heads 的视频特征编码器。"""

    def __init__(
        self,
        num_numeric_features: int,
        category_vocab_sizes: Dict[str, int],
        dense_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        max_tags_per_video: int = 8,
    ):
        super().__init__()
        self.dense_dim = dense_dim
        self.max_tags_per_video = max_tags_per_video

        cat_emb_dim = 16
        self.video_type_emb = nn.Embedding(category_vocab_sizes['video_type'], cat_emb_dim)
        self.upload_type_emb = nn.Embedding(category_vocab_sizes['upload_type'], cat_emb_dim)
        self.music_type_emb = nn.Embedding(category_vocab_sizes['music_type'], cat_emb_dim)
        self.tag_emb = nn.Embedding(category_vocab_sizes['tag'], cat_emb_dim, padding_idx=0)

        fusion_dim = num_numeric_features + cat_emb_dim * 4
        self.numeric_norm = nn.LayerNorm(num_numeric_features)
        self.trunk = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dense_dim),
            nn.LayerNorm(dense_dim),
            nn.GELU(),
        )
        self.entropy_head = nn.Sequential(
            nn.Linear(dense_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(dense_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        numeric = self.numeric_norm(batch['numeric_feats'])
        video_type_emb = self.video_type_emb(batch['video_type_idx'])
        upload_type_emb = self.upload_type_emb(batch['upload_type_idx'])
        music_type_emb = self.music_type_emb(batch['music_type_idx'])

        tag_emb = self.tag_emb(batch['tag_ids'])
        tag_mask = batch['tag_mask'].unsqueeze(-1)
        pooled_tag_emb = (tag_emb * tag_mask).sum(dim=1) / tag_mask.sum(dim=1).clamp(min=1.0)

        fused = torch.cat([
            numeric,
            video_type_emb,
            upload_type_emb,
            music_type_emb,
            pooled_tag_emb,
        ], dim=-1)

        dense_feat = self.trunk(fused)
        entropy_score = self.entropy_head(dense_feat)
        intrinsic_value = self.value_head(dense_feat)

        return {
            'video_dense_feat': dense_feat,
            'entropy_score': entropy_score,
            'intrinsic_value': intrinsic_value,
        }


def dataframe_to_encoder_inputs(df: pd.DataFrame, device: str = 'cpu') -> Dict[str, torch.Tensor]:
    """将视频特征表转换为 encoder 输入 tensor。"""
    numeric = torch.tensor(df[NUMERIC_FEATURES].to_numpy(dtype=np.float32), device=device)
    video_type_idx = torch.tensor(df['video_type_idx'].to_numpy(dtype=np.int64), device=device)
    upload_type_idx = torch.tensor(df['upload_type_idx'].to_numpy(dtype=np.int64), device=device)
    music_type_idx = torch.tensor(df['music_type_idx'].to_numpy(dtype=np.int64), device=device)
    tag_ids = torch.tensor(np.stack(df['tag_ids'].to_numpy()), dtype=torch.long, device=device)
    tag_mask = torch.tensor(np.stack(df['tag_mask'].to_numpy()), dtype=torch.float32, device=device)

    return {
        'numeric_feats': numeric,
        'video_type_idx': video_type_idx,
        'upload_type_idx': upload_type_idx,
        'music_type_idx': music_type_idx,
        'tag_ids': tag_ids,
        'tag_mask': tag_mask,
    }
