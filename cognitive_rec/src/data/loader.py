"""
loader.py
=========
数据加载模块：从 CSV 文件加载所有数据。

从 dataset.py 提取的独立模块。
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def load_data(
    data_dir: str,
    sample_users: Optional[int] = None,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载所有数据文件。

    Returns:
        logs_df        : 合并后的交互日志 (已按 user_id + time_ms 排序)
        random_logs_df : 随机曝光日志 (is_rand=1)
        video_feat_df  : 视频统计特征
        video_basic_df : 视频基础特征
        llm_feat_df    : LLM 提取的视频特征 (若无则 None)
    """
    data_dir = Path(data_dir)

    # ── 1. 交互日志（优先使用 filtered 文件） ─────────────────
    standard_frames = []
    random_logs_df = pd.DataFrame()

    for fname in ['log_standard_500k_part1.csv',
                  'filtered_log_standard_4_08_to_4_21_1k.csv',
                  'log_standard_4_08_to_4_21_1k.csv']:
        path = data_dir / fname
        if path.exists():
            standard_frames.append(pd.read_csv(path))
            break

    for fname in ['log_standard_500k_part2.csv',
                  'filtered_log_standard_4_22_to_5_08_1k.csv',
                  'log_standard_4_22_to_5_08_1k.csv']:
        path = data_dir / fname
        if path.exists():
            standard_frames.append(pd.read_csv(path))
            break

    # 单独加载 random log
    for fname in ['log_random_500k.csv',
                  'filtered_log_random_4_22_to_5_08_1k.csv',
                  'log_random_4_22_to_5_08_1k.csv']:
        random_path = data_dir / fname
        if random_path.exists():
            random_logs_df = pd.read_csv(random_path)
            break

    # 合并所有日志
    all_frames = standard_frames + ([random_logs_df] if not random_logs_df.empty else [])
    logs_df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()

    if not logs_df.empty and 'time_ms' in logs_df.columns:
        logs_df = logs_df.sort_values(['user_id', 'time_ms']).reset_index(drop=True)

    # ── 2. 视频统计特征（优先使用 filtered 文件） ──────────────
    video_feat_df = None
    for fname in ['video_features_statistic_500k.csv',
                  'filtered_video_features_statistic.csv',
                  'video_features_statistic_1k.csv', 'video_features_statistic.csv']:
        path = data_dir / fname
        if path.exists():
            video_feat_df = pd.read_csv(path)
            break

    # ── 3. 视频基础特征（优先使用 filtered 文件） ──────────────
    video_basic_df = None
    for fname in ['video_features_basic_500k.csv',
                  'filtered_video_features_basic.csv',
                  'video_features_basic_1k.csv', 'video_features_basic.csv']:
        path = data_dir / fname
        if path.exists():
            video_basic_df = pd.read_csv(path)
            break

    # ── 4. LLM 特征（可选） ────────────────────────────────────
    llm_feat_df = None
    llm_path = data_dir / 'llm_video_features.csv'
    if llm_path.exists():
        llm_feat_df = pd.read_csv(llm_path)

    # ── 5. 采样用户（可选） ────────────────────────────────────
    if sample_users and not logs_df.empty:
        np.random.seed(random_seed)
        sampled = np.random.choice(
            logs_df['user_id'].unique(),
            size=min(sample_users, logs_df['user_id'].nunique()),
            replace=False,
        )
        logs_df = logs_df[logs_df['user_id'].isin(sampled)].reset_index(drop=True)
        # 同时过滤 random logs
        if not random_logs_df.empty:
            random_logs_df = random_logs_df[random_logs_df['user_id'].isin(sampled)].reset_index(drop=True)

    return logs_df, random_logs_df, video_feat_df, video_basic_df, llm_feat_df
