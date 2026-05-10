"""
data_utils.py
=============
���据加载和预处理工具函数。

LLM 特征优先策略：
  - LLM 10 维语义特征直接替代手工 entropy/intrinsic_value
  - VideoFeatureEncoder 仅生成 64 维 dense embedding
  - 手工 entropy/value 仅作为无 LLM 特征时的 fallback
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from cognitive_rec.src.config import DataConfig, VideoFeatureConfig, TrainConfig
from cognitive_rec.src.data.dataset import CognitiveRecDataset, cognitive_rec_collate_fn
from cognitive_rec.src.data.loader import load_data
from cognitive_rec.src.data.features import (
    compute_entropy_vectorized, compute_intrinsic_value_vectorized,
    build_user_profile_table,
)
from cognitive_rec.src.data.user_encoder import (
    load_user_features, preprocess_user_features, build_user_feature_table,
)
from cognitive_rec.src.models.video_feature_encoder import (
    VideoFeatureEncoder, build_video_raw_feature_table, dataframe_to_encoder_inputs,
    NUMERIC_FEATURES,
)


def build_datasets_and_loaders(
    data_cfg: DataConfig,
    video_cfg: VideoFeatureConfig,
    train_cfg: TrainConfig,
) -> Tuple[CognitiveRecDataset, DataLoader, DataLoader, CognitiveRecDataset, CognitiveRecDataset]:
    """
    加载数据、预计算视频特征并划分 train/val/test。

    Returns:
        full_dataset: 完整数据集
        train_loader: 训练 DataLoader
        val_loader: 验证 DataLoader
        train_ds: 训练子集
        val_ds: 验证子集
    """
    # 加载数据（包含分离的 random logs）
    logs_df, random_logs_df, video_feat_df, video_basic_df, llm_feat_df = load_data(
        data_dir=data_cfg.data_dir,
        sample_users=data_cfg.sample_users,
        random_seed=data_cfg.random_seed,
    )

    if logs_df.empty:
        raise RuntimeError(f"未找到交互日志，请检查 {data_cfg.data_dir}")

    # 构建原始视频特征表
    video_raw_df, vocabularies = build_video_raw_feature_table(
        video_feat_df, video_basic_df, max_tags_per_video=video_cfg.max_tags_per_video,
    )

    # 手工 entropy/value 作为 fallback（novelty seeking 计算仍需要）
    teacher_entropy = compute_entropy_vectorized(video_feat_df, video_basic_df).astype(np.float32)
    teacher_value = compute_intrinsic_value_vectorized(video_feat_df).astype(np.float32)

    # 构建视频特征表（用于 novelty seeking 计算）
    video_feature_table = {}
    for i, row in enumerate(video_feat_df.itertuples()):
        video_feature_table[int(row.video_id)] = {
            'entropy_total': float(teacher_entropy[i]),
            'intrinsic_value': float(teacher_value[i]),
        }

    # 构建用户画像（从 random logs 计算 novelty seeking）
    user_profile_table = build_user_profile_table(
        random_logs_df, logs_df, video_feature_table
    )

    # 加载用户特征（人口统计 + onehot）
    user_feat_table, user_feat_demo_dim, user_feat_onehot_dim = {}, 0, 18
    user_df = load_user_features(data_cfg.data_dir)
    if not user_df.empty:
        user_feat_table, user_feat_demo_dim, user_feat_onehot_dim = build_user_feature_table(user_df)

    # VideoFeatureEncoder 仅用于生成 64 维 dense embedding
    # 固定 seed：让随机投影至少可复现，避免每次重启实验都换一组特征
    device = train_cfg.device
    _vfe_rng = torch.Generator(device='cpu').manual_seed(42)
    with torch.random.fork_rng(devices=[device] if device == 'cuda' else []):
        torch.manual_seed(42)
        if device == 'cuda':
            torch.cuda.manual_seed_all(42)
        video_encoder = VideoFeatureEncoder(
            num_numeric_features=len(NUMERIC_FEATURES),
            category_vocab_sizes={
                'video_type': len(vocabularies['video_type']),
                'upload_type': len(vocabularies['upload_type']),
                'music_type': len(vocabularies['music_type']),
                'tag': len(vocabularies['tag']),
            },
            dense_dim=video_cfg.dense_dim,
            hidden_dim=video_cfg.hidden_dim,
            dropout=video_cfg.dropout,
            max_tags_per_video=video_cfg.max_tags_per_video,
        ).to(device)

        encoder_inputs = dataframe_to_encoder_inputs(video_raw_df, device=device)
        with torch.no_grad():
            encoded = video_encoder(encoder_inputs)

    video_dense = np.nan_to_num(encoded['video_dense_feat'].detach().cpu().numpy().astype(np.float32), nan=0.0)

    video_dense_map = {
        int(video_id): {
            'video_dense_feat': video_dense[i],
        }
        for i, video_id in enumerate(video_raw_df['video_id'].tolist())
    }

    full_dataset = CognitiveRecDataset(
        logs_df=logs_df,
        video_feat_df=video_feat_df,
        video_basic_df=video_basic_df,
        llm_feat_df=llm_feat_df,
        seq_len=data_cfg.seq_len,
        min_seq_len=data_cfg.min_seq_len,
        verbose=True,
        cache_dir=str(Path(train_cfg.save_dir) / 'dataset_cache'),
        data_dir=data_cfg.data_dir,
        user_profile_table=user_profile_table,
        user_feat_table=user_feat_table,
        user_feat_demo_dim=user_feat_demo_dim,
        user_feat_onehot_dim=user_feat_onehot_dim,
    )
    full_dataset.video_feature_table.update(video_dense_map)

    # 时序划分（避免数据泄露）
    train_ds, val_ds, test_ds = full_dataset.split_by_time(
        train_ratio=data_cfg.train_ratio,
        val_ratio=data_cfg.val_ratio,
    )

    # DataLoader: A100 上 num_workers ~= min(物理核数, 8) 通常最佳；
    # 过多 workers 在共享 dataset 拷贝下反而拖慢。Windows 仍建议 0。
    nw = train_cfg.num_workers
    persistent = nw > 0
    common_kwargs = dict(
        collate_fn=cognitive_rec_collate_fn, num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    if persistent:
        common_kwargs['prefetch_factor'] = 4

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, drop_last=True,
        **common_kwargs,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg.batch_size, shuffle=False, **common_kwargs,
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg.batch_size, shuffle=False, **common_kwargs,
    )

    return full_dataset, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
