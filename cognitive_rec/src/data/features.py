"""
features.py
==========
特征计算模块：信息熵、内在价值、用户画像计算。

从 dataset.py 和 unbiased_buffer.py 提取的独立模块。
"""

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _get_numeric_col(df: pd.DataFrame, col: str, default: float) -> np.ndarray:
    """安全获取数值列并转为 numpy 向量。"""
    if col in df.columns:
        series = df[col]
    else:
        series = pd.Series(default, index=df.index)
    return series.fillna(default).to_numpy(dtype=np.float64)


def _get_text_col(df: pd.DataFrame, col: str, default: str) -> pd.Series:
    """安全获取文本列。"""
    if col in df.columns:
        series = df[col]
    else:
        series = pd.Series(default, index=df.index)
    return series.fillna(default).astype(str)


def compute_entropy_vectorized(
    stat_df: pd.DataFrame,
    basic_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """
    使用 statistic + basic 两张表联合、矩阵并行计算所有视频的信息熵 H(V)。

    设计思路：
      1. statistic 表提供显式行为统计（play/like/share/comment/follow/long_view）
      2. basic 表提供内容先验（video_duration、分辨率、video_type）
      3. 将两类信号映射到统一的信息分量矩阵后做向量化熵计算

    最终熵越高，表示内容与反馈共同体现出更高的信息密度。
    """
    EPS = 1e-10

    # ── 1. 行为统计矩阵 ─────────────────────────────────────
    show = np.maximum(_get_numeric_col(stat_df, 'show_cnt', 1.0), 1.0)
    play = np.maximum(_get_numeric_col(stat_df, 'play_cnt', 0.0), 1.0)

    behavior_matrix = np.stack([
        np.minimum(_get_numeric_col(stat_df, 'play_cnt', 0.0) / show, 1.0),
        np.minimum(_get_numeric_col(stat_df, 'like_cnt', 0.0) / show, 1.0),
        np.minimum(_get_numeric_col(stat_df, 'share_cnt', 0.0) / show, 1.0),
        np.minimum(_get_numeric_col(stat_df, 'comment_cnt', 0.0) / show, 1.0),
        np.minimum(_get_numeric_col(stat_df, 'follow_cnt', 0.0) / show, 1.0),
        np.minimum(_get_numeric_col(stat_df, 'long_time_play_cnt', 0.0) / show, 1.0),
    ], axis=-1)

    # ── 2. basic 内容先验矩阵 ───────────────────────────────
    if basic_df is not None:
        basic_aligned = basic_df.set_index('video_id').reindex(stat_df['video_id']).reset_index()

        duration = np.maximum(_get_numeric_col(basic_aligned, 'video_duration', 10000.0), 1.0)
        width = np.maximum(_get_numeric_col(basic_aligned, 'server_width', 720.0), 1.0)
        height = np.maximum(_get_numeric_col(basic_aligned, 'server_height', 1280.0), 1.0)
        video_type = _get_text_col(basic_aligned, 'video_type', 'NORMAL')

        duration_scale = max(float(np.percentile(duration, 99)), 1.0)
        resolution = width * height
        resolution_scale = max(float(np.percentile(resolution, 99)), 1.0)

        duration_norm = np.clip(np.log1p(duration) / np.log1p(duration_scale), 0.0, 1.0)
        resolution_norm = np.clip(np.log1p(resolution) / np.log1p(resolution_scale), 0.0, 1.0)
        completion_rate = np.minimum(_get_numeric_col(stat_df, 'complete_play_cnt', 0.0) / play, 1.0)
        valid_play_rate = np.minimum(_get_numeric_col(stat_df, 'valid_play_cnt', 0.0) / play, 1.0)
        ad_flag = (video_type.to_numpy() == 'AD').astype(np.float64)

        content_matrix = np.stack([
            duration_norm,
            resolution_norm,
            completion_rate,
            valid_play_rate,
            1.0 - ad_flag,
        ], axis=-1)
    else:
        content_matrix = np.full((len(stat_df), 5), 0.5, dtype=np.float64)

    # ── 3. 合并为统一信息矩阵并做并行熵计算 ───────────────────
    info_matrix = np.concatenate([behavior_matrix, content_matrix], axis=-1)
    info_matrix = np.clip(info_matrix, EPS, 1.0)
    info_matrix = info_matrix / info_matrix.sum(axis=-1, keepdims=True)

    entropy = -np.sum(info_matrix * np.log2(info_matrix), axis=-1)
    max_entropy = math.log2(info_matrix.shape[-1])
    return entropy / max_entropy


def compute_intrinsic_value_vectorized(df: pd.DataFrame) -> np.ndarray:
    """
    向量化计算所有视频的内在价值 IV(V)。

    IV = 0.20*completion + 0.20*long_view + 0.20*social
       + 0.15*comment_depth + 0.10*follow_depth + 0.15*anti_hate

    深层含义：内在价值衡量一个视频"值得被看"的程度。
    不依赖推荐算法的曝光偏见，而是从视频本身的多维互动深度来评估。
    """
    show = np.maximum(df.get('show_cnt', 1.0).values.astype(np.float64), 1.0)
    play = np.maximum(df.get('play_cnt', 0).values.astype(np.float64), 1.0)

    completion = np.minimum(df.get('complete_play_cnt', 0).values / play, 1.0)
    long_view  = np.minimum(df.get('long_time_play_cnt', 0).values / play, 1.0)
    social     = np.minimum(
        (df.get('comment_cnt', 0).values + df.get('follow_cnt', 0).values
         + df.get('share_cnt', 0).values) / show, 1.0,
    )
    comment_cnt = df.get('comment_cnt', 0).values.astype(np.float64)
    comment_depth = np.minimum(
        df.get('direct_comment_cnt', 0).values / np.maximum(comment_cnt, 1), 1.0,
    )
    like_cnt = df.get('like_cnt', 0).values.astype(np.float64)
    follow_depth = np.minimum(df.get('follow_cnt', 0).values / np.maximum(like_cnt, 1), 1.0)
    anti_hate = 1.0 - np.minimum(df.get('report_cnt', 0).values / show, 1.0)

    iv = (0.20 * completion + 0.20 * long_view + 0.20 * social
          + 0.15 * comment_depth + 0.10 * follow_depth + 0.15 * anti_hate)
    return np.clip(iv, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────
# 默认视频特征
# ─────────────────────────────────────────────────────────────────

_DEFAULT_VIDEO_FEAT = {
    'entropy_total'      : 0.5,
    'entropy_stat'       : 0.5,
    'entropy_var'       : 0.5,
    'semantic_entropy'   : 0.5,
    'intrinsic_value'    : 0.5,
    'educational_value'  : 0.5,
    'emotional_value'    : 0.5,
    'artistic_quality'   : 0.5,
    'social_value'       : 0.5,
    'entertainment_value': 0.5,
    'video_dense_feat'   : np.zeros(64, dtype=np.float32),
    'video_duration'     : 10000.0,
    'show_cnt'          : 1.0,
    'play_cnt'          : 0.0,
    'like_cnt'          : 0.0,
    'long_view_rate'    : 0.0,
}

VIDEO_DENSE_DIM = 64


# ─────────────────────────────────────────────────────────────────
# 用户画像计算
# ─────────────────────────────────────────────────────────────────

def compute_user_novelty_seeking(
    random_logs_df: pd.DataFrame,
    video_feature_table: Dict[int, Dict],
) -> Dict[int, Dict[int, float]]:
    """
    从随机曝光数据计算用户的 Novelty Seeking 指标。

    Novelty Seeking 定义：
      用户在随机曝光下的正向反馈率 / 全局平均正向反馈率

    原理：
      - 高 novelty seeking = 在随机曝光下更容易被新内容吸引
      - 低 novelty seeking = 只对熟悉的/特定类型感兴趣

    Returns:
        user_novelty_seeking: user_id -> {'score': float, 'n_samples': int, 'uncertainty': float}
    """
    if random_logs_df is None or random_logs_df.empty:
        return {}

    results = {}

    def compute_feedback_score(row) -> float:
        return (
            1.0 * row.get('is_like', 0)
            + 1.5 * row.get('long_view', 0)
            + 2.0 * row.get('is_comment', 0)
            + 2.0 * row.get('is_follow', 0)
            + 2.0 * row.get('is_forward', 0)
            - 3.0 * row.get('is_hate', 0)
        )

    # 全局基准：所有随机曝光下的正向反馈率
    all_feedbacks = random_logs_df.apply(compute_feedback_score, axis=1)
    global_positive_rate = (all_feedbacks > 0).mean()

    # 按用户分组计算
    for user_id, group in random_logs_df.groupby('user_id'):
        n_samples = len(group)
        feedbacks = group.apply(compute_feedback_score, axis=1)

        # 用户在随机曝光下的正向反馈率
        user_positive_rate = (feedbacks > 0).mean()

        # 相对基准的 ratio
        novelty_score = user_positive_rate / (global_positive_rate + 1e-8)

        # Clamp 到 [0, 2]，1.0 = 与全局平均相同
        novelty_score = np.clip(novelty_score, 0.0, 2.0)

        # 不确定性：样本量越少，不确定性越高
        uncertainty = 1.0 / (1.0 + np.log1p(n_samples))

        # 平均播放进度（随机曝光下的engagement proxy）
        avg_play_progress = group.get('play_progress', pd.Series([0.5])).mean()

        # 探索内容的熵：用户接触的内容类型多样性
        entropies = []
        for vid in group['video_id']:
            feat = video_feature_table.get(int(vid), {})
            entropies.append(feat.get('entropy_total', 0.5))
        content_entropy = np.std(entropies) if entropies else 0.0

        results[user_id] = {
            'novelty_seeking_score': float(novelty_score),
            'n_random_exposures': n_samples,
            'uncertainty': float(uncertainty),
            'avg_play_progress_rand': float(avg_play_progress),
            'content_diversity_rand': float(content_entropy),
        }

    return results


def build_user_profile_table(
    random_logs_df: pd.DataFrame,
    standard_logs_df: pd.DataFrame,
    video_feature_table: Dict[int, Dict],
) -> Dict[int, Dict]:
    """
    从 random 和 standard logs 构建综合用户画像。

    用于：
      1. novelty seeking 指标
      2. 无偏偏好估计
      3. 倾向分数 (propensity)

    Returns:
        user_profiles: user_id -> profile dict
    """
    profiles = {}

    # 从 random logs 计算 novelty seeking
    novelty_data = compute_user_novelty_seeking(random_logs_df, video_feature_table)

    # 计算全局统计
    all_feedbacks = []
    if standard_logs_df is not None and not standard_logs_df.empty:
        def compute_feedback(row):
            return (
                1.0 * row.get('is_like', 0)
                + 1.5 * row.get('long_view', 0)
                + 2.0 * row.get('is_comment', 0)
                + 2.0 * row.get('is_follow', 0)
                + 2.0 * row.get('is_forward', 0)
                - 3.0 * row.get('is_hate', 0)
            )
        all_feedbacks = standard_logs_df.apply(compute_feedback, axis=1)

    global_avg_feedback = all_feedbacks.mean() if len(all_feedbacks) > 0 else 0.0

    # 合并所有用户
    all_users = set()
    if novelty_data:
        all_users.update(novelty_data.keys())
    if standard_logs_df is not None and not standard_logs_df.empty:
        all_users.update(standard_logs_df['user_id'].unique())

    for user_id in all_users:
        profile = novelty_data.get(user_id, {
            'novelty_seeking_score': 1.0,  # 默认中性
            'n_random_exposures': 0,
            'uncertainty': 1.0,
            'avg_play_progress_rand': 0.5,
            'content_diversity_rand': 0.0,
        })

        profiles[user_id] = {
            'novelty_seeking_score': profile['novelty_seeking_score'],
            'novelty_seeking_confidence': 1.0 - profile['uncertainty'],
            'n_random_exposures': profile['n_random_exposures'],
            'avg_play_progress_rand': profile['avg_play_progress_rand'],
            'content_diversity_rand': profile['content_diversity_rand'],
            'is_explorer': profile['novelty_seeking_score'] > 1.0,  # 探索型用户
            'global_avg_feedback': float(global_avg_feedback),
        }

    return profiles
