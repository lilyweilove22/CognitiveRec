"""
dataset.py
==========
CognitiveRecDataset: 认知稳态推荐系统的 PyTorch Dataset。

支持新的四维 Reward 系统和 LLM 多维语义特征：
  - 10 维语义特征（收益 + 代价）
  - 3 维去偏特征
  - 64 维 dense embedding
"""

import os
import math
import hashlib
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from cognitive_rec.src.data.loader import load_data
from cognitive_rec.src.data.features import (
    compute_entropy_vectorized,
    compute_intrinsic_value_vectorized,
    build_user_profile_table,
    _DEFAULT_VIDEO_FEAT,
    VIDEO_DENSE_DIM,
)


# ─────────────────────────────────────────────────────────────────
# 新增：LLM 语义特征配置
# ─────────────────────────────────────────────────────────────────

# 10 维语义特征索引
SEMANTIC_FEATURES = [
    'knowledge_utility',       # 0: 知识收益
    'practical_utility',      # 1: 实用收益
    'emotional_resonance',   # 2: 情绪共鸣
    'aesthetic_quality',     # 3: 审美质量
    'social_conversation',   # 4: 社交潜力
    'entertainment_strength', # 5: 娱乐强度
    'novelty_potential',     # 6: 新颖潜力
    'cognitive_load',        # 7: 认知负荷
    'affective_load',        # 8: 情绪负担
    'narrative_complexity',  # 9: 叙事复杂度
]

# 3 维去偏特征索引
DEBIAS_FEATURES = [
    'debiased_preference_score',  # 0: 去偏偏好得分
    'exposure_dependency',        # 1: 曝光依赖度
    'robust_quality',             # 2: 鲁棒质量
]

SEMANTIC_DIM = len(SEMANTIC_FEATURES)  # 10
DEBIAS_DIM = len(DEBIAS_FEATURES)      # 3
BEHAVIOR_DIM = 7                       # is_click, is_like, is_follow, is_comment, is_forward, long_view, play_ratio


# ─────────────────────────────────────────────────────────────────
# 常量
# ─────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent.parent / 'data'


class _SampleIndex:
    """
    轻量级样本索引：只存 (user_id, group_row_index) 元组，
    特征在 __getitem__ 时实时查表，避免 OOM。
    """
    __slots__ = ('samples',)

    def __init__(self, samples: List[tuple]):
        self.samples = samples  # List[(uid, row_idx)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]  # Return (uid, row_idx) tuple only


def exponential_decay_weights(seq_len: int, half_life: int = 10) -> np.ndarray:
    """指数衰减权重，越近期的交互权重越大。用于 E_rolling。"""
    decay = math.log(2) / half_life
    indices = np.arange(seq_len)
    weights = np.exp(-decay * (seq_len - 1 - indices))
    return weights / weights.sum()


# ─────────────────────────────────────────────────────────────────
# 主 Dataset 类
# ─────────────────────────────────────────────────────────────────

class CognitiveRecDataset(Dataset):
    """
    认知稳态推荐数据集。

    每个样本输出：
      - history_video_ids : LongTensor [N]        历史 N 个视频索引 ID
      - history_mask      : FloatTensor [N]       有效位置 mask
      - history_llm_feats : FloatTensor [N, 7]    历史 LLM 语义特征
                           [edu, emotion, artistic, social, entertainment, intrinsic, entropy]
      - history_entropies : FloatTensor [N]       历史熵序列
      - target_video_id   : LongTensor             目标视频索引 ID
      - target_entropy    : FloatTensor [1]        目标视频熵
      - target_llm_feats  : FloatTensor [7]        目标视频 7维 LLM 特征
      - e_rolling         : FloatTensor [1]        滑动平均认知负荷
      - cognitive_capacity: FloatTensor [1]        用户认知容量
      - reward_dict       : dict                   各维度反馈
    """

    FEEDBACK_COLS = [
        'is_click', 'is_like', 'is_follow', 'is_comment',
        'is_forward', 'is_hate', 'long_view', 'play_time_ms', 'duration_ms',
    ]

    def __init__(
        self,
        logs_df: pd.DataFrame,
        video_feat_df: Optional[pd.DataFrame] = None,
        video_basic_df: Optional[pd.DataFrame] = None,
        llm_feat_df: Optional[pd.DataFrame] = None,
        seq_len: int = 50,
        min_seq_len: int = 5,
        verbose: bool = True,
        cache_dir: Optional[str] = None,
        data_dir: Optional[str] = None,
        user_profile_table: Optional[Dict[int, Dict]] = None,
        user_feat_table: Optional[Dict[int, np.ndarray]] = None,
        user_feat_demo_dim: int = 12,
        user_feat_onehot_dim: int = 18,
    ):
        self.seq_len = seq_len
        self.min_seq_len = min_seq_len
        self.verbose = verbose
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # 用户画像表（从 random logs 计算）
        self.user_profile_table = user_profile_table if user_profile_table else {}

        # 用户特征表（人口统计 + onehot）
        self.user_feat_table = user_feat_table if user_feat_table else {}
        self.user_feat_demo_dim = user_feat_demo_dim
        self.user_feat_onehot_dim = user_feat_onehot_dim

        # ── video_id → 索引映射 (0 = padding) ────────────────
        # 仅以 logs 中出现过的视频建词表（避免长尾噪声 + 过大词表）
        all_vids: List[int] = []
        if not logs_df.empty:
            all_vids.extend(logs_df['video_id'].unique().tolist())
        all_vids = sorted(set(all_vids))

        self.video_id_to_idx = {vid: i + 1 for i, vid in enumerate(all_vids)}
        self.idx_to_video_id = {i + 1: vid for i, vid in enumerate(all_vids)}
        self.num_items = len(all_vids) + 1

        if self.verbose:
            print(f"[Dataset] {self.num_items} unique videos (incl. padding=0)")

        # ── 视频特征表 ────────────────────────────────────────
        self.video_feature_table = self._build_video_feature_table(
            video_feat_df, video_basic_df, llm_feat_df, logs_df
        )

        # ── 按用户分组日志 ────────────────────────────────────
        self.user_groups: Dict[int, pd.DataFrame] = {}
        if not logs_df.empty:
            for uid, group in logs_df.groupby('user_id'):
                self.user_groups[uid] = group.sort_values('time_ms').reset_index(drop=True)

        # ── 构建样本列表（支持磁盘缓存） ─────────────────────
        data_dir_for_cache = data_dir if data_dir else str(DATA_DIR)
        cache_key = self._cache_key(len(logs_df) if not logs_df.empty else 0, data_dir_for_cache)
        self.samples = self._load_or_build_samples(cache_key, data_dir_for_cache)
        # 预缓存用户组为 numpy 数组加速 __getitem__
        self._prebuild_user_arrays()

        if self.verbose:
            print(f"[Dataset] {len(self.samples):,} samples from {len(self.user_groups):,} users")

        # 统计 novelty seeking 用户分布
        if self.user_profile_table:
            explorers = sum(1 for p in self.user_profile_table.values() if p.get('is_explorer', False))
            total = len(self.user_profile_table)
            if self.verbose:
                print(f"[Dataset] Novelty Seeking: {explorers}/{total} ({100*explorers/total:.1f}%) 探索型用户")

    # ───────────────────────────────────────────────────────────
    # 内部构建方法
    # ───────────────────────────────────────────────────────────

    def _build_video_feature_table(
        self,
        video_feat_df: Optional[pd.DataFrame],
        video_basic_df: Optional[pd.DataFrame],
        llm_feat_df: Optional[pd.DataFrame],
        logs_df: pd.DataFrame,
    ) -> Dict[int, Dict]:
        """
        构建 video_id → 特征字典的查找表。

        支持两层特征：
        1. 统计层：entropy_total, intrinsic_value, video_dense_feat
        2. LLM 层（新）：semantic_vector(10维), debias_vector(3维)
        """
        table: Dict[int, Dict] = {}

        # 1. 统计特征 → 向量化计算熵 + 内在价值
        if video_feat_df is not None:
            entropies = compute_entropy_vectorized(video_feat_df, video_basic_df)
            intrinsic_values = compute_intrinsic_value_vectorized(video_feat_df)
            show = np.maximum(video_feat_df.get('show_cnt', 1.0).values.astype(np.float64), 1.0)
            long_view_rate = np.minimum(
                video_feat_df.get('long_time_play_cnt', 0).values / show, 1.0,
            )

            for idx, row in enumerate(video_feat_df.itertuples()):
                vid = int(row.video_id)
                ent = float(entropies[idx])
                table[vid] = {
                    'entropy_total'    : ent,
                    'entropy_stat'     : ent,
                    'intrinsic_value'  : float(intrinsic_values[idx]),
                    'semantic_entropy' : ent,
                    'video_duration'   : float(getattr(row, 'video_duration', 10000)),
                    'show_cnt'         : float(getattr(row, 'show_cnt', 1)),
                    'play_cnt'         : float(getattr(row, 'play_cnt', 0)),
                    'like_cnt'         : float(getattr(row, 'like_cnt', 0)),
                    'long_view_rate'   : float(long_view_rate[idx]),
                    # 新增：LLM 语义特征（从统计特征近似构造）
                    'semantic_vector'  : self._construct_pseudo_semantic(ent, intrinsic_values[idx]),
                    'debias_vector'    : np.zeros(DEBIAS_DIM, dtype=np.float32),
                }

            if self.verbose:
                print(f"[Dataset] 向量化计算 {len(video_feat_df):,} 视频特征完成")

        # 2. LLM/附加语义特征覆盖（若有）
        if llm_feat_df is not None:
            for row in llm_feat_df.itertuples():
                vid = int(row.video_id)
                if vid not in table:
                    table[vid] = dict(_DEFAULT_VIDEO_FEAT)

                # 提取 10 维语义向量
                semantic_vec = np.zeros(SEMANTIC_DIM, dtype=np.float32)
                for i, feat in enumerate(SEMANTIC_FEATURES):
                    if hasattr(row, feat):
                        val = getattr(row, feat)
                        if pd.notna(val):
                            semantic_vec[i] = float(val)
                table[vid]['semantic_vector'] = semantic_vec

                # LLM 特征替代手工特征
                # intrinsic_value ← LLM 效用维度（前6维）的均值
                utility_mean = float(semantic_vec[:6].mean())
                table[vid]['intrinsic_value'] = utility_mean

                # entropy_total ← LLM novelty_potential + cognitive_load 的加权
                table[vid]['entropy_total'] = float(
                    0.5 * semantic_vec[6] + 0.5 * semantic_vec[7]  # novelty + cognitive_load
                )

                # 兼容旧字段
                if hasattr(row, 'intrinsic_value') and pd.notna(getattr(row, 'intrinsic_value', None)):
                    table[vid]['intrinsic_value'] = float(row.intrinsic_value)
                if hasattr(row, 'video_dense_feat') and pd.notna(getattr(row, 'video_dense_feat', None)):
                    table[vid]['video_dense_feat'] = np.asarray(row.video_dense_feat, dtype=np.float32)

        # 3. 日志中出现但不在特征表中的视频 → 默认值
        if not logs_df.empty:
            for vid in logs_df['video_id'].unique():
                vid = int(vid)
                if vid not in table:
                    table[vid] = dict(_DEFAULT_VIDEO_FEAT)

        return table

    @staticmethod
    def _construct_pseudo_semantic(entropy: float, intrinsic_value: float) -> np.ndarray:
        """
        从统计特征构造伪语义向量（当无 LLM 特征时使用）。

        10 维语义特征：
        - 前6维为效用特征，从 intrinsic_value 近似
        - 后4维从 entropy 近似
        """
        vec = np.zeros(SEMANTIC_DIM, dtype=np.float32)
        # 效用特征（前6维）
        vec[0] = intrinsic_value * 0.8  # knowledge
        vec[1] = intrinsic_value * 0.9  # practical
        vec[2] = intrinsic_value        # emotional
        vec[3] = intrinsic_value * 0.6  # aesthetic
        vec[4] = intrinsic_value * 0.5  # social
        vec[5] = intrinsic_value        # entertainment
        # 代价特征
        vec[6] = entropy                # novelty_potential
        vec[7] = entropy                # cognitive_load
        vec[8] = 0.3                   # affective_load (固定中等)
        vec[9] = entropy * 0.5         # narrative_complexity
        return vec

    def _get_data_file_mtime(self, data_dir: Path) -> float:
        """获取数据文件的最后修改时间，用于缓存失效检测。"""
        mtimes = []
        for fname in ['filtered_video_features_statistic.csv', 'video_features_statistic_1k.csv',
                      'video_features_statistic.csv',
                      'filtered_video_features_basic.csv', 'video_features_basic_1k.csv',
                      'video_features_basic.csv',
                      'filtered_log_standard_4_08_to_4_21_1k.csv', 'log_standard_4_08_to_4_21_1k.csv',
                      'filtered_log_standard_4_22_to_5_08_1k.csv', 'log_standard_4_22_to_5_08_1k.csv',
                      'filtered_log_random_4_22_to_5_08_1k.csv', 'log_random_4_22_to_5_08_1k.csv',
                      'llm_video_features.csv']:
            path = data_dir / fname
            if path.exists():
                mtimes.append(path.stat().st_mtime)
        return max(mtimes) if mtimes else 0.0

    def _cache_key(self, n_logs: int, data_dir: str) -> str:
        """生成缓存文件的唯一 key（基于数据集配置和数据文件修改时间）。"""
        import hashlib
        data_mtime = self._get_data_file_mtime(Path(data_dir))
        raw = f"seq{self.seq_len}_min{self.min_seq_len}_logs{n_logs}_items{self.num_items}_mtime{data_mtime:.6f}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def _load_or_build_samples(self, cache_key: str, data_dir: str) -> _SampleIndex:
        """构建轻量级样本索引: 只存 (user_id, position) 元组。"""
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = self.cache_dir / f'idx_{cache_key}.pkl'
            if cache_path.exists():
                if self.verbose:
                    print(f"[Dataset] 从索引缓存加载: {cache_path}")
                with open(cache_path, 'rb') as f:
                    tuples = pickle.load(f)
                if self.verbose:
                    print(f"[Dataset] {len(tuples):,} samples indexed")
                return _SampleIndex(tuples)

        # 构建索引: (uid, row_idx)
        if self.verbose:
            print(f"[Dataset] 构建样本索引...")
        tuples = []
        for uid, group in self.user_groups.items():
            n = len(group)
            for t in range(self.min_seq_len, n):
                tuples.append((uid, t))
        if self.verbose:
            print(f"[Dataset] {len(tuples):,} samples indexed from {len(self.user_groups):,} users")

        if self.cache_dir is not None:
            cache_path = self.cache_dir / f'idx_{cache_key}.pkl'
            with open(cache_path, 'wb') as f:
                pickle.dump(tuples, f, protocol=pickle.HIGHEST_PROTOCOL)
            size_mb = cache_path.stat().st_size / 1024 / 1024
            if self.verbose:
                print(f"[Dataset] 索引已缓存: {cache_path} ({size_mb:.1f} MB)")

        return _SampleIndex(tuples)

    def _build_samples_generator(self):
        """
        构建样本的生成器版本 (避免把所有样本放在内存里)。
        与 _build_samples 逻辑相同，但用 yield 替代 append。
        """
        decayed_weights = exponential_decay_weights(self.seq_len, half_life=10)

        for uid, group in self.user_groups.items():
            n = len(group)
            for t in range(self.min_seq_len, n):
                hist_start = max(0, t - self.seq_len)
                history_vids_raw = group.iloc[hist_start:t]['video_id'].tolist()
                pad_len = self.seq_len - len(history_vids_raw)
                history_vids_raw = [0] * pad_len + history_vids_raw

                history_ids = [self.video_id_to_idx.get(int(v), 0) for v in history_vids_raw]

                history_entropies = np.zeros(self.seq_len, dtype=np.float32)
                history_video_feats = np.zeros((self.seq_len, VIDEO_DENSE_DIM), dtype=np.float32)

                for i, vid_raw in enumerate(history_vids_raw):
                    if vid_raw == 0: continue
                    feat = self.video_feature_table.get(int(vid_raw), _DEFAULT_VIDEO_FEAT)
                    history_entropies[i] = feat.get('entropy_total', 0.5)
                    history_video_feats[i] = np.asarray(
                        feat.get('video_dense_feat', np.zeros(64, dtype=np.float32)),
                        dtype=np.float32,
                    )

                e_rolling = float(np.dot(decayed_weights, history_entropies))
                valid_mask = np.array(history_vids_raw) != 0
                cognitive_capacity = float(history_entropies[valid_mask].mean()) if valid_mask.any() else 0.5

                target_row = group.iloc[t]
                target_vid_raw = int(target_row['video_id'])
                target_idx = self.video_id_to_idx.get(target_vid_raw, 0)
                target_feat = self.video_feature_table.get(target_vid_raw, _DEFAULT_VIDEO_FEAT)

                reward_dict = {}
                for col in self.FEEDBACK_COLS:
                    reward_dict[col] = float(target_row.get(col, 0))
                reward_dict['is_rand'] = float(target_row.get('is_rand', 0))

                mask = [0.0] * pad_len + [1.0] * (self.seq_len - pad_len)
                target_video_dense_feat = np.asarray(
                    target_feat.get('video_dense_feat', np.zeros(64, dtype=np.float32)),
                    dtype=np.float32,
                )
                target_semantic_feats = target_feat.get(
                    'semantic_vector',
                    self._construct_pseudo_semantic(target_feat.get('entropy_total', 0.5), target_feat.get('intrinsic_value', 0.5))
                )
                target_debias_feats = target_feat.get('debias_vector', np.zeros(DEBIAS_DIM, dtype=np.float32))

                user_profile = self.user_profile_table.get(uid, {})
                novelty_score = user_profile.get('novelty_seeking_score', 1.0)
                novelty_confidence = user_profile.get('novelty_seeking_confidence', 0.0)

                user_feat = self.user_feat_table.get(uid, None)
                if user_feat is not None:
                    user_demographic = user_feat[:self.user_feat_demo_dim].astype(np.float32)
                    user_onehot = user_feat[self.user_feat_demo_dim:].astype(np.float32)
                else:
                    user_demographic = np.zeros(self.user_feat_demo_dim, dtype=np.float32)
                    user_onehot = np.zeros(self.user_feat_onehot_dim, dtype=np.float32)

                yield {
                    'user_id': uid,
                    'history_video_ids': history_ids,
                    'history_mask': mask,
                    'history_entropies': history_entropies,
                    'history_video_feats': history_video_feats,
                    'target_video_id': target_idx,
                    'target_entropy': target_feat.get('entropy_total', 0.5),
                    'target_intrinsic_value': target_feat.get('intrinsic_value', 0.5),
                    'target_video_dense_feat': target_video_dense_feat,
                    'target_semantic_feats': target_semantic_feats,
                    'target_debias_feats': target_debias_feats,
                    'e_rolling': e_rolling,
                    'cognitive_capacity': cognitive_capacity,
                    'reward_dict': reward_dict,
                    'timestamp': int(target_row.get('time_ms', 0)),
                    'novelty_seeking_score': novelty_score,
                    'novelty_seeking_confidence': novelty_confidence,
                    'is_explorer': user_profile.get('is_explorer', False),
                    'user_demographic': user_demographic,
                    'user_onehot': user_onehot,
                }

    def _build_samples(self) -> List[Dict]:
        """
        构建所有训练样本。

        对每个用户，从第 min_seq_len 个交互开始滑动窗口：
          history = [max(0, t-N) .. t-1]
          target  = t
        """
        samples = []
        decayed_weights = exponential_decay_weights(self.seq_len, half_life=10)

        for uid, group in self.user_groups.items():
            n = len(group)

            for t in range(self.min_seq_len, n):
                hist_start = max(0, t - self.seq_len)
                history_vids_raw = group.iloc[hist_start:t]['video_id'].tolist()

                # Padding 到 seq_len（左侧补 0）
                pad_len = self.seq_len - len(history_vids_raw)
                history_vids_raw = [0] * pad_len + history_vids_raw

                # 映射为索引 ID
                history_ids = [
                    self.video_id_to_idx.get(int(v), 0) for v in history_vids_raw
                ]

                # 历史熵 + 64维视频 dense 特征
                history_entropies = np.zeros(self.seq_len, dtype=np.float32)
                history_video_feats = np.zeros((self.seq_len, VIDEO_DENSE_DIM), dtype=np.float32)

                for i, vid_raw in enumerate(history_vids_raw):
                    if vid_raw == 0:
                        continue
                    feat = self.video_feature_table.get(int(vid_raw), _DEFAULT_VIDEO_FEAT)
                    history_entropies[i] = feat.get('entropy_total', 0.5)
                    history_video_feats[i] = np.asarray(
                        feat.get('video_dense_feat', np.zeros(64, dtype=np.float32)),
                        dtype=np.float32,
                    )

                # E_rolling: 指数加权平均
                e_rolling = float(np.dot(decayed_weights, history_entropies))

                # Cognitive capacity: 有效历史熵均值
                valid_mask = np.array(history_vids_raw) != 0
                if valid_mask.any():
                    cognitive_capacity = float(history_entropies[valid_mask].mean())
                else:
                    cognitive_capacity = 0.5

                # 目标视频
                target_row = group.iloc[t]
                target_vid_raw = int(target_row['video_id'])
                target_idx = self.video_id_to_idx.get(target_vid_raw, 0)
                target_feat = self.video_feature_table.get(target_vid_raw, _DEFAULT_VIDEO_FEAT)

                # 各维度反馈
                reward_dict = {}
                for col in self.FEEDBACK_COLS:
                    reward_dict[col] = float(target_row.get(col, 0))
                reward_dict['is_rand'] = float(target_row.get('is_rand', 0))

                # 有效位置 mask
                mask = [0.0] * pad_len + [1.0] * (self.seq_len - pad_len)

                # 目标视频的 64 维 dense 特征
                target_video_dense_feat = np.asarray(
                    target_feat.get('video_dense_feat', np.zeros(64, dtype=np.float32)),
                    dtype=np.float32,
                )

                # 目标视频的 10 维语义特征和 3 维去偏特征
                target_semantic_feats = target_feat.get(
                    'semantic_vector',
                    self._construct_pseudo_semantic(target_feat.get('entropy_total', 0.5), target_feat.get('intrinsic_value', 0.5))
                )
                target_debias_feats = target_feat.get('debias_vector', np.zeros(DEBIAS_DIM, dtype=np.float32))

                # 用户 Novelty Seeking 画像（从 random logs 计算）
                user_profile = self.user_profile_table.get(uid, {})
                novelty_score = user_profile.get('novelty_seeking_score', 1.0)
                novelty_confidence = user_profile.get('novelty_seeking_confidence', 0.0)

                # 用户特征向量（人口统计 + onehot）
                user_feat = self.user_feat_table.get(uid, None)
                if user_feat is not None:
                    user_demographic = user_feat[:self.user_feat_demo_dim].astype(np.float32)
                    user_onehot = user_feat[self.user_feat_demo_dim:].astype(np.float32)
                else:
                    user_demographic = np.zeros(self.user_feat_demo_dim, dtype=np.float32)
                    user_onehot = np.zeros(self.user_feat_onehot_dim, dtype=np.float32)

                samples.append({
                    'user_id'                 : uid,
                    'history_video_ids'       : history_ids,
                    'history_mask'            : mask,
                    'history_entropies'       : history_entropies,
                    'history_video_feats'     : history_video_feats,
                    'target_video_id'         : target_idx,
                    'target_entropy'          : target_feat.get('entropy_total', 0.5),
                    'target_intrinsic_value'  : target_feat.get('intrinsic_value', 0.5),
                    'target_video_dense_feat' : target_video_dense_feat,
                    # 新增：LLM 语义特征
                    'target_semantic_feats'   : target_semantic_feats,
                    'target_debias_feats'     : target_debias_feats,
                    # 原有字段
                    'e_rolling'               : e_rolling,
                    'cognitive_capacity'      : cognitive_capacity,
                    'reward_dict'             : reward_dict,
                    'timestamp'               : int(target_row.get('time_ms', 0)),
                    # 用户画像
                    'novelty_seeking_score'   : novelty_score,
                    'novelty_seeking_confidence': novelty_confidence,
                    'is_explorer'            : user_profile.get('is_explorer', False),
                    # 用户特征
                    'user_demographic'        : user_demographic,
                    'user_onehot'             : user_onehot,
                })

        return samples

    # ───────────────────────────────────────────────────────────
    # Dataset 接口
    # ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        entry = self.samples[idx]
        if isinstance(entry, tuple):
            # 索引模式: (uid, t) → 实时构建特征
            return self._build_sample_from_index(*entry)
        # 兼容旧模式: 预构建的样本 dict
        s = entry
        return {
            'user_id': s['user_id'],
            'history_video_ids': torch.LongTensor(s['history_video_ids']),
            'history_mask': torch.FloatTensor(s['history_mask']),
            'history_entropies': torch.FloatTensor(s['history_entropies']),
            'history_video_feats': torch.FloatTensor(s['history_video_feats']),
            'target_video_id': torch.tensor(s['target_video_id'], dtype=torch.long),
            'target_entropy': torch.tensor([s['target_entropy']], dtype=torch.float),
            'target_intrinsic_value': torch.tensor([s['target_intrinsic_value']], dtype=torch.float),
            'target_video_dense_feat': torch.FloatTensor(s['target_video_dense_feat']),
            'target_semantic_feats': torch.FloatTensor(s.get('target_semantic_feats', np.zeros(SEMANTIC_DIM, dtype=np.float32))),
            'target_debias_feats': torch.FloatTensor(s.get('target_debias_feats', np.zeros(DEBIAS_DIM, dtype=np.float32))),
            'e_rolling': torch.tensor([s['e_rolling']], dtype=torch.float),
            'cognitive_capacity': torch.tensor([s['cognitive_capacity']], dtype=torch.float),
            'reward_dict': s['reward_dict'],
            'novelty_seeking_score': torch.tensor([s.get('novelty_seeking_score', 1.0)], dtype=torch.float),
            'novelty_seeking_confidence': torch.tensor([s.get('novelty_seeking_confidence', 0.0)], dtype=torch.float),
            'is_explorer': s.get('is_explorer', False),
            'user_demographic': torch.FloatTensor(s.get('user_demographic', np.zeros(12, dtype=np.float32))),
            'user_onehot': torch.FloatTensor(s.get('user_onehot', np.zeros(18, dtype=np.float32))),
        }

    def _prebuild_user_arrays(self):
        """预缓存用户序列为 numpy 数组，加速 __getitem__ 实时构建。"""
        if not hasattr(self, 'user_groups') or not self.user_groups:
            return
        self._ug_vids = {}; self._ug_times = {}; self._ug_feedback = {}
        for uid, grp in self.user_groups.items():
            self._ug_vids[uid] = grp['video_id'].values.astype(np.int64)
            self._ug_times[uid] = grp['time_ms'].values.astype(np.int64)
            # Pre-build all feedback columns as float32 array
            fb = np.zeros((len(grp), len(self.FEEDBACK_COLS) + 1), dtype=np.float32)
            for ci, col in enumerate(self.FEEDBACK_COLS):
                fb[:, ci] = grp[col].values.astype(np.float32)
            fb[:, -1] = grp['is_rand'].values.astype(np.float32) if 'is_rand' in grp.columns else 0
            self._ug_feedback[uid] = fb

    def _build_sample_from_index(self, uid: int, t: int) -> Dict:
        """从 (user_id, position) 索引实时构建一个样本（全数组操作，零 DataFrame 访问）。"""
        vids_arr = self._ug_vids.get(uid)
        fb_arr = self._ug_feedback.get(uid)

        hist_start = max(0, t - self.seq_len)
        history_vids_raw = vids_arr[hist_start:t] if vids_arr is not None else []
        pad_len = self.seq_len - len(history_vids_raw)
        if pad_len > 0:
            history_vids_raw = np.pad(history_vids_raw, (pad_len, 0), constant_values=0)

        history_ids = [self.video_id_to_idx.get(int(v), 0) for v in history_vids_raw]
        history_entropies = np.zeros(self.seq_len, dtype=np.float32)
        history_video_feats = np.zeros((self.seq_len, VIDEO_DENSE_DIM), dtype=np.float32)
        for i, vid_raw in enumerate(history_vids_raw):
            if vid_raw == 0: continue
            feat = self.video_feature_table.get(int(vid_raw), _DEFAULT_VIDEO_FEAT)
            history_entropies[i] = feat.get('entropy_total', 0.5)
            history_video_feats[i] = np.nan_to_num(feat.get('video_dense_feat', np.zeros(64, dtype=np.float32)), nan=0.0)

        # 历史行为特征（7 维）：6 个二值反馈 + 1 个归一化观看比例
        # FEEDBACK_COLS 顺序: is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, play_time_ms, duration_ms
        # 选取前 7 列（剔除 is_hate, 加入 long_view）+ play_ratio
        history_behaviors = np.zeros((self.seq_len, BEHAVIOR_DIM), dtype=np.float32)
        if fb_arr is not None and t > hist_start:
            real_start = hist_start
            real_end = t
            real_len = real_end - real_start
            hist_fb = fb_arr[real_start:real_end]  # (real_len, 10) = 9 feedback + is_rand
            # 列索引对照 FEEDBACK_COLS
            IDX_CLICK, IDX_LIKE, IDX_FOLLOW, IDX_COMMENT, IDX_FORWARD = 0, 1, 2, 3, 4
            IDX_LONG_VIEW, IDX_PLAY_MS, IDX_DUR_MS = 6, 7, 8
            dst_start = self.seq_len - real_len
            history_behaviors[dst_start:, 0] = hist_fb[:, IDX_CLICK]
            history_behaviors[dst_start:, 1] = hist_fb[:, IDX_LIKE]
            history_behaviors[dst_start:, 2] = hist_fb[:, IDX_FOLLOW]
            history_behaviors[dst_start:, 3] = hist_fb[:, IDX_COMMENT]
            history_behaviors[dst_start:, 4] = hist_fb[:, IDX_FORWARD]
            history_behaviors[dst_start:, 5] = hist_fb[:, IDX_LONG_VIEW]
            dur = np.clip(hist_fb[:, IDX_DUR_MS], 100.0, None)
            play_ratio = np.clip(hist_fb[:, IDX_PLAY_MS] / dur, 0.0, 1.5) / 1.5
            history_behaviors[dst_start:, 6] = play_ratio

        # e_rolling
        decay = np.log(2) / 10
        idx_arr = np.arange(self.seq_len)
        weights = np.exp(-decay * (self.seq_len - 1 - idx_arr))
        weights = weights / weights.sum()
        e_rolling = float(np.dot(weights, history_entropies))

        valid_mask = history_vids_raw != 0
        cognitive_capacity = float(history_entropies[valid_mask].mean()) if valid_mask.any() else 0.5

        # Target: use pre-built arrays, no DataFrame access
        target_vid_raw = int(vids_arr[t])
        target_idx = self.video_id_to_idx.get(target_vid_raw, 0)
        target_feat = self.video_feature_table.get(target_vid_raw, _DEFAULT_VIDEO_FEAT)

        # Reward from pre-built feedback array
        reward_dict = {}
        if fb_arr is not None:
            for ci, col in enumerate(self.FEEDBACK_COLS):
                reward_dict[col] = float(fb_arr[t, ci])
            reward_dict['is_rand'] = float(fb_arr[t, -1])
        else:
            for col in self.FEEDBACK_COLS:
                reward_dict[col] = 0.0
            reward_dict['is_rand'] = 0.0

        mask = [0.0] * pad_len + [1.0] * (self.seq_len - pad_len)
        target_dense = target_feat.get('video_dense_feat', np.zeros(64, dtype=np.float32))
        target_semantic = target_feat.get('semantic_vector',
            self._construct_pseudo_semantic(target_feat.get('entropy_total', 0.5), target_feat.get('intrinsic_value', 0.5)))
        target_debias = target_feat.get('debias_vector', np.zeros(DEBIAS_DIM, dtype=np.float32))

        up = self.user_profile_table.get(uid, {})
        uf = self.user_feat_table.get(uid, None)
        if uf is not None:
            ud = uf[:self.user_feat_demo_dim].astype(np.float32)
            uo = uf[self.user_feat_demo_dim:].astype(np.float32)
        else:
            ud = np.zeros(self.user_feat_demo_dim, dtype=np.float32)
            uo = np.zeros(self.user_feat_onehot_dim, dtype=np.float32)

        return {
            'user_id': uid,
            'history_video_ids': torch.LongTensor(history_ids),
            'history_mask': torch.FloatTensor(mask),
            'history_entropies': torch.FloatTensor(history_entropies),
            'history_video_feats': torch.FloatTensor(history_video_feats),
            'history_behaviors': torch.FloatTensor(history_behaviors),
            'target_video_id': torch.tensor(target_idx, dtype=torch.long),
            'target_entropy': torch.tensor([target_feat.get('entropy_total', 0.5)], dtype=torch.float),
            'target_intrinsic_value': torch.tensor([target_feat.get('intrinsic_value', 0.5)], dtype=torch.float),
            'target_video_dense_feat': torch.FloatTensor(target_dense),
            'target_semantic_feats': torch.FloatTensor(target_semantic),
            'target_debias_feats': torch.FloatTensor(target_debias),
            'e_rolling': torch.tensor([e_rolling], dtype=torch.float),
            'cognitive_capacity': torch.tensor([cognitive_capacity], dtype=torch.float),
            'reward_dict': reward_dict,
            'novelty_seeking_score': torch.tensor([up.get('novelty_seeking_score', 1.0)], dtype=torch.float),
            'novelty_seeking_confidence': torch.tensor([up.get('novelty_seeking_confidence', 0.0)], dtype=torch.float),
            'is_explorer': up.get('is_explorer', False),
            'user_demographic': torch.FloatTensor(ud),
            'user_onehot': torch.FloatTensor(uo),
        }

    def get_video_feature(self, video_id: int, feature_name: str) -> float:
        feat = self.video_feature_table.get(int(video_id), _DEFAULT_VIDEO_FEAT)
        return feat.get(feature_name, 0.5)

    @property
    def vocab_size(self) -> int:
        return self.num_items

    def split_by_time(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> Tuple['CognitiveRecDataset', 'CognitiveRecDataset', 'CognitiveRecDataset']:
        """
        按时间戳划分数据集为训练集、验证集、测试集。

        时序划分确保：
          - 训练集：最早的数据
          - 验证集：中间时间段
          - 测试集：最新的数据

        避免数据泄露，符合推荐系统的评估原则。

        Returns:
            (train_dataset, val_dataset, test_dataset)
        """
        if not self.samples:
            raise ValueError("Dataset is empty")

        # 按时间戳排序样本 (兼容 tuple 和 dict 格式)
        first = self.samples[0]
        if isinstance(first, tuple):
            def _ts(s): return self.user_groups[s[0]].iloc[s[1]]['time_ms']
        else:
            def _ts(s): return s['timestamp']
        sorted_samples = sorted(self.samples, key=_ts)
        n = len(sorted_samples)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_samples = sorted_samples[:n_train]
        val_samples = sorted_samples[n_train:n_train + n_val]
        test_samples = sorted_samples[n_train + n_val:]

        if self.verbose:
            train_time_range = (_ts(train_samples[0]), _ts(train_samples[-1])) if train_samples else (0, 0)
            val_time_range = (_ts(val_samples[0]), _ts(val_samples[-1])) if val_samples else (0, 0)
            test_time_range = (_ts(test_samples[0]), _ts(test_samples[-1])) if test_samples else (0, 0)
            print(f"[Dataset] 时序划分完成:")
            print(f"  Train: {len(train_samples):,} samples, time: {train_time_range[0]} ~ {train_time_range[1]}")
            print(f"  Val:   {len(val_samples):,} samples, time: {val_time_range[0]} ~ {val_time_range[1]}")
            print(f"  Test:  {len(test_samples):,} samples, time: {test_time_range[0]} ~ {test_time_range[1]}")

        train_ds = self._create_subset(train_samples)
        val_ds = self._create_subset(val_samples)
        test_ds = self._create_subset(test_samples)

        return train_ds, val_ds, test_ds

    def _create_subset(self, samples: List[Dict]) -> 'CognitiveRecDataset':
        """创建当前数据集的一个子集（共享特征表等）。"""
        subset = object.__new__(CognitiveRecDataset)
        subset.seq_len = self.seq_len
        subset.min_seq_len = self.min_seq_len
        subset.verbose = False
        subset.cache_dir = None
        subset.video_id_to_idx = self.video_id_to_idx
        subset.idx_to_video_id = self.idx_to_video_id
        subset.num_items = self.num_items
        subset.video_feature_table = self.video_feature_table
        subset.user_groups = self.user_groups
        subset.samples = samples
        subset.FEEDBACK_COLS = self.FEEDBACK_COLS
        subset.user_profile_table = self.user_profile_table
        subset.user_feat_table = self.user_feat_table
        subset.user_feat_demo_dim = self.user_feat_demo_dim
        subset.user_feat_onehot_dim = self.user_feat_onehot_dim
        subset._construct_pseudo_semantic = self._construct_pseudo_semantic
        subset._prebuild_user_arrays()
        return subset


# ─────────────────────────────────────────────────────────────────
# Collate 函数
# ─────────────────────────────────────────────────────────────────

def cognitive_rec_collate_fn(batch: List[Dict]) -> Dict:
    """
    将 batch 中各样本组装成 Tensor。

    新增字段：
      - target_semantic_feats: FloatTensor [B, 10]  LLM 语义特征
      - target_debias_feats  : FloatTensor [B, 3]   去偏特征
    """
    history_video_ids       = torch.stack([b['history_video_ids'] for b in batch])
    history_mask            = torch.stack([b['history_mask'] for b in batch])
    history_entropies       = torch.stack([b['history_entropies'] for b in batch])
    history_video_feats     = torch.stack([b['history_video_feats'] for b in batch])
    # 历史行为特征（DIEN 风格）：每个 token 携带其反馈类型/观看深度
    if 'history_behaviors' in batch[0]:
        history_behaviors = torch.stack([b['history_behaviors'] for b in batch])
    else:
        history_behaviors = torch.zeros(
            history_video_ids.shape[0], history_video_ids.shape[1], BEHAVIOR_DIM,
        )
    target_video_id         = torch.stack([b['target_video_id'] for b in batch])
    target_entropy          = torch.stack([b['target_entropy'] for b in batch])
    target_intrinsic_value  = torch.stack([b['target_intrinsic_value'] for b in batch])
    target_video_dense_feat = torch.stack([b['target_video_dense_feat'] for b in batch])
    # 新增：LLM 语义特征
    target_semantic_feats   = torch.stack([b['target_semantic_feats'] for b in batch])
    target_debias_feats     = torch.stack([b['target_debias_feats'] for b in batch])
    # 原有字段
    e_rolling               = torch.stack([b['e_rolling'] for b in batch])
    cognitive_capacity       = torch.stack([b['cognitive_capacity'] for b in batch])

    reward_keys = batch[0]['reward_dict'].keys()
    reward_dict = {
        k: torch.FloatTensor([b['reward_dict'][k] for b in batch])
        for k in reward_keys
    }

    return {
        'user_id'                 : [b['user_id'] for b in batch],
        'history_video_ids'       : history_video_ids,
        'history_mask'            : history_mask,
        'history_entropies'       : history_entropies,
        'history_video_feats'     : history_video_feats,
        'history_behaviors'       : history_behaviors,
        'target_video_id'         : target_video_id,
        'target_entropy'          : target_entropy,
        'target_intrinsic_value'  : target_intrinsic_value,
        'target_video_dense_feat' : target_video_dense_feat,
        # 新增：LLM 语义特征
        'target_semantic_feats'   : target_semantic_feats,
        'target_debias_feats'     : target_debias_feats,
        # 原有字段
        'e_rolling'               : e_rolling,
        'cognitive_capacity'      : cognitive_capacity,
        'reward_dict'             : reward_dict,
        # 用户画像
        'novelty_seeking_score'   : torch.stack([b['novelty_seeking_score'] for b in batch]),
        'novelty_seeking_confidence': torch.stack([b['novelty_seeking_confidence'] for b in batch]),
        'is_explorer'            : torch.BoolTensor([b['is_explorer'] for b in batch]),
        # 用户特征
        'user_demographic'       : torch.stack([b['user_demographic'] for b in batch]),
        'user_onehot'            : torch.stack([b['user_onehot'] for b in batch]),
    }
