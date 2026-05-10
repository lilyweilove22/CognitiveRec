"""
config.py
=========
集中管理所有超参数和配置。

包含：
  - 数据路径配置
  - 数据集参数 (seq_len, min_seq_len)
  - State Encoder 参数 (d_model, n_heads, n_layers, ...)
  - Reward 函数参数 (omega_surprise, omega_value, omega_cognitive)
  - RL Agent 参数 (cql_alpha, bc_lambda, gamma, tau, lr)
  - 训练参数 (batch_size, epochs, eval_interval)
"""

import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─── 项目根目录 ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # cognitive_rec/src/ → 项目根
DATA_DIR = PROJECT_ROOT / 'data'
SAVE_DIR = PROJECT_ROOT / 'cognitive_rec' / 'checkpoints'
LOG_DIR  = PROJECT_ROOT / 'cognitive_rec' / 'logs'


# ─── 自动设备选择 ────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


@dataclass
class DataConfig:
    """数据集配置。"""
    data_dir        : str = str(DATA_DIR)
    seq_len         : int = 50        # 历史序列长度 N
    min_seq_len     : int = 3         # 最小有效历史长度
    sample_users    : Optional[int] = None  # 采样用户数 (None=全量)
    random_seed     : int = 42
    train_ratio     : float = 0.8
    val_ratio       : float = 0.1
    # test_ratio = 1 - train_ratio - val_ratio


@dataclass
class UserEncoderConfig:
    """用户特征编码器配置。"""
    enabled         : bool = True     # 是否集成用户特征
    demographic_dim : int = 12        # 人口统计特征维度（数值4 + 类别5 + 二值3）
    onehot_dim      : int = 18        # One-hot 加密特征维度
    user_emb_dim    : int = 32        # 用户 embedding 维度
    behavior_dim    : int = 9         # 用户行为统计特征维度
    behavior_emb_dim: int = 16        # 行为特征 embedding 维度


@dataclass
class EncoderConfig:
    """Transformer State Encoder 配置。"""
    d_model      : int = 64       # Transformer 隐层维度
    n_heads      : int = 4        # 多头注意力头数
    n_layers     : int = 2        # Transformer 层数
    d_ff         : int = 256      # 前馈网络隐层维度
    dropout      : float = 0.1    # Dropout 率
    max_seq_len  : int = 50       # 最大序列长度 (应与 DataConfig.seq_len 一致)
    video_feat_dim : int = 64     # 视频高维 dense 特征维度
    semantic_dim   : int = 0     # 视频语义特征维度（替换 LLM 10 维）
    use_positional : bool = True
    use_user_features : bool = True  # 是否在 state 中集成用户特征
    user_emb_dim     : int = 32      # 用户 embedding 维度（需与 UserEncoderConfig 一致）

    @property
    def state_dim(self) -> int:
        dim = self.d_model + 16 + 1  # U_trans + content_last + E_rolling
        if self.use_user_features:
            # +d_model (u_attn) + d_model (u_pool) + user_emb_dim
            dim += self.d_model * 2 + self.user_emb_dim
        return dim


@dataclass
class VideoFeatureConfig:
    """视频特征编码器配置。"""
    dense_dim            : int = 64
    hidden_dim           : int = 128
    dropout              : float = 0.1
    max_tags_per_video   : int = 8
    use_precomputed_video_dense : bool = True
    feature_version      : str = 'dense_v1'


@dataclass
class LLMFeatureConfig:
    """LLM 语义压缩模块配置。"""
    enabled           : bool = True    # 是否启用 LLM 特征
    provider          : str = 'dashscope'  # openai / anthropic / local / dashscope (千问)
    model             : str = ''
    api_key           : Optional[str] = None
    base_url          : Optional[str] = None
    n_samples         : int = 3000     # 采样评估的视频数量
    batch_size        : int = 10        # LLM API 批量大小
    max_workers       : int = 4         # 并发线程数
    temperature       : float = 0.1
    output_path       : str = 'data/llm_video_features.csv'
    resume            : bool = True     # 断点续传


@dataclass
class RewardConfig:
    """
    奖励函数配置（基于第一性原则的四维 Reward 系统）。

    R_total = w_engage * R_engage + w_utility * R_utility + w_auth * R_auth - w_cost * R_cost

    四维 Reward：
      - Engagement: 即时投入度（用户愿不愿意把注意力给这个视频）
      - Utility: 内容效用（多维语义特征的匹配度）
      - Debiased Gain: 真实偏好增益（基于随机曝光去偏）
      - Cognitive Cost: 认知代价（信息过载和注意力透支）
    """
    # 权重配置
    w_engage  : float = 0.25   # 即时投入度权重
    w_utility : float = 0.35   # 内容效用权重
    w_auth    : float = 0.20  # 真实偏好增益权重
    w_cost    : float = 0.20   # 认知代价权重

    # 可学习权重选项
    use_learnable_weights : bool = False  # 是否让权重成为可学习参数
    weight_entropy_reg     : float = 0.01  # 权重熵正则化系数

    # 向后兼容（已废弃）
    omega_surprise  : float = 1.0   # [已废弃] 旧版 Surprise 权重
    omega_value     : float = 0.8   # [已废弃] 旧版 Value 权重
    omega_cognitive : float = 0.6   # [已废弃] 旧版 CognitiveMatch 权重


@dataclass
class RLConfig:
    """强化学习 Agent 配置（v2: action_dim=16，弱 BC + PG，γ=0.9）。"""
    # 16 维动作空间（语义化，详见 derive_action.py）：
    #   [0:6]   六类内容偏好
    #   [6]     反馈强度
    #   [7]     认知状态
    #   [8]     情绪状态
    #   [9]     探索倾向
    #   [10:16] 用户嵌入投影
    action_dim   : int = 16
    n_ranking_dims: int = 16     # 全部用于打分调制
    n_control_dims: int = 0
    hidden_dim   : int = 256
    cql_alpha    : float = 0.5    # 兼容字段，未启用真正 CQL
    bc_lambda    : float = 0.3    # ↓ 从 2.0 降到 0.3，让 PG 主导
    asa_lambda   : float = 0.0    # 关闭 ASA
    use_pg       : bool = True    # 加 PG loss = -E[Q(s, π(s))]
    pg_weight    : float = 1.0
    gamma        : float = 0.9    # ↓ 从 0.95 降到 0.9 抑制 Q 发散
    tau          : float = 0.005
    lr_actor     : float = 1e-4   # ↓ 从 3e-4 降到 1e-4 配合弱 BC
    lr_critic    : float = 3e-4
    crr_beta     : float = 0.5    # ↓ 从 1.0 降，让 advantage 对比更鲜明
    reward_scale : float = 1.0


@dataclass
class TrainConfig:
    """训练配置。"""
    batch_size      : int = 1024
    epochs          : int = 50
    eval_interval   : int = 1       # 每 N 个 epoch 评估一次
    save_interval   : int = 10      # 每 N 个 epoch 保存一次
    log_interval    : int = 100     # 每 N 步打印一次日志
    num_workers     : int = 8        # DataLoader workers；Linux 建议 min(cpu, 8)，Windows 建议 0
    bc_pretrain_steps : int = 1000  # BC 预训练步数
    early_stopping_patience : int = 0  # Early Stopping 耐心值，0=禁用
    device          : str = DEVICE
    save_dir        : str = str(SAVE_DIR)
    log_dir         : str = str(LOG_DIR)


# ─── 便捷函数：获取完整配置 ──────────────────────────────────────────
def get_default_configs():
    """返回所有默认配置的元组。"""
    return DataConfig(), EncoderConfig(), UserEncoderConfig(), VideoFeatureConfig(), RewardConfig(), RLConfig(), TrainConfig()
