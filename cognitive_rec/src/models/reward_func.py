"""
reward_func.py
==============
基于第一性原则的奖励函数：用户长期净收益最大化。

核心公式：
  R_total = w1 * R_engage + w2 * R_utility + w3 * R_auth - w4 * R_cost

四大维度：
  1. Engagement (即时投入): 用户愿不愿意把注意力给这个视频
  2. Utility (内容效用): 视频的内在多维价值
  3. Debiased Gain (真实偏好): 基于随机曝光数据去偏后的偏好增益
  4. Cognitive Cost (认知代价): 推荐给用户带来的注意力负担

设计原则：
  - 不是"人工拼接抽象概念"，而是建模用户净收益
  - 充分利用 KuaiRand 随机曝光数据进行去偏
  - 可学习的权重允许自适应调整
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple


class RewardModel(nn.Module):
    """
    第一性原则 Reward 模型。

    核心问题：
      推荐系统不是优化点击，而是优化"用户在有限注意力下获得的净收益"。

    四维 reward：
      R_total = w1 * R_engage + w2 * R_utility + w3 * R_auth - w4 * R_cost
    """

    # LLM 语义特征索引（对应 llm_feature_extractor.py 输出的 10 维语义轴）
    SEMANTIC_IDX = {
        'knowledge_utility': 0,
        'practical_utility': 1,
        'emotional_resonance': 2,
        'aesthetic_quality': 3,
        'social_conversation': 4,
        'entertainment_strength': 5,
        'novelty_potential': 6,
        'cognitive_load': 7,
        'affective_load': 8,
        'narrative_complexity': 9,
    }

    def __init__(
        self,
        # 各维度权重
        w_engage: float = 0.25,
        w_utility: float = 0.35,
        w_auth: float = 0.20,
        w_cost: float = 0.20,
        # 用户偏好维度权重（用于 utility 匹配）
        user_pref_dim: int = 6,  # 用户偏好向量维度
        # 可学习权重选项
        use_learnable_weights: bool = False,
        weight_entropy_reg: float = 0.01,
        # 用户特征利用
        use_user_features: bool = True,
        user_emb_dim: int = 32,
    ):
        super().__init__()
        self.user_pref_dim = user_pref_dim
        self.use_learnable_weights = use_learnable_weights
        self.weight_entropy_reg = weight_entropy_reg
        self.use_user_features = use_user_features

        if use_learnable_weights:
            init_values = torch.tensor([w_engage, w_utility, w_auth, w_cost])
            init_values = init_values.clamp(min=1e-6)
            self.omega_raw = nn.Parameter(torch.log(init_values))
        else:
            self.w_engage = w_engage
            self.w_utility = w_utility
            self.w_auth = w_auth
            self.w_cost = w_cost

        # 用户 embedding → 个性化 reward 参数
        if use_user_features:
            # 用户偏好向量（6维匹配语义效用前6维）
            self.user_pref_net = nn.Sequential(
                nn.Linear(user_emb_dim, 32),
                nn.GELU(),
                nn.Linear(32, user_pref_dim),
                nn.Sigmoid(),
            )
            # 用户情绪敏感度（标量）
            self.user_affective_net = nn.Sequential(
                nn.Linear(user_emb_dim, 16),
                nn.GELU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

    def _get_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """获取四维权重。"""
        if self.use_learnable_weights:
            w = torch.softmax(self.omega_raw, dim=0)
            return w[0], w[1], w[2], w[3]
        device = next(self.parameters()).device if list(self.parameters()) else 'cpu'
        return (
            torch.tensor(self.w_engage, device=device),
            torch.tensor(self.w_utility, device=device),
            torch.tensor(self.w_auth, device=device),
            torch.tensor(self.w_cost, device=device),
        )

    def get_weight_entropy_reg(self) -> torch.Tensor:
        """
        权重熵正则化：鼓励权重分布保持均匀，防止 collapse。
        返回 +entropy * coef（标量）。调用方将其作为正向项加入 loss
        （loss = task_loss - reg），或如本类做法在 reward 上加。
        """
        if not self.use_learnable_weights:
            return torch.tensor(0.0)
        w = torch.softmax(self.omega_raw, dim=0)
        entropy = -(w * torch.log(w + 1e-8)).sum()
        return entropy * self.weight_entropy_reg

    # ═══════════════════════════════════════════════════════════════
    # 维度 1：Engagement (即时投入)
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def calc_engagement(
        reward_dict: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        计算即时投入度 R_engage ∈ [0, 1]。

        回答：这个内容对用户有没有真实吸引力？

        信号组合：
          - 点击意愿（is_click）
          - 观看深度（play_progress, long_view）
          - 互动意愿（相比纯观看）

        公式：
          R_engage = 0.4 * click_signal + 0.4 * watch_depth + 0.2 * interaction_signal
        """
        B = reward_dict['is_like'].shape[0]
        device = reward_dict['is_like'].device

        # 1. 点击信号（0 或 1）
        click_signal = reward_dict.get('is_click', torch.zeros(B, device=device))
        click_signal = torch.clamp(click_signal, 0.0, 1.0)

        # 2. 观看深度（连续信号，解决 99.7% 样本无显式反馈的问题）
        if 'play_time_ms' in reward_dict and 'duration_ms' in reward_dict:
            duration = reward_dict['duration_ms'].clamp(min=100)  # 避免除零
            play_ratio = reward_dict['play_time_ms'] / duration
            # 观看进度 ∈ [0, 1.5+]，clip 后映射
            watch_depth = torch.clamp(play_ratio, 0.0, 1.5) / 1.5
        else:
            # fallback：用 long_view 作为代理
            watch_depth = reward_dict.get('long_view', torch.zeros(B, device=device))

        # 3. 互动信号（评论/分享/关注 > 点赞 > 纯观看）
        interaction = (
            2.0 * reward_dict.get('is_comment', torch.zeros(B, device=device)) +
            2.0 * reward_dict.get('is_forward', torch.zeros(B, device=device)) +
            2.0 * reward_dict.get('is_follow', torch.zeros(B, device=device)) +
            1.0 * reward_dict.get('is_like', torch.zeros(B, device=device))
        )
        interaction_signal = torch.clamp(interaction / 2.0, 0.0, 1.0)

        # 综合：点击40% + 观看40% + 互动20%
        engagement = 0.4 * click_signal + 0.4 * watch_depth + 0.2 * interaction_signal
        return torch.clamp(engagement, 0.0, 1.0)

    # ═══════════════════════════════════════════════════════════════
    # 维度 2：Utility (内容效用)
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def calc_utility(
        semantic_feats: torch.Tensor,
        user_preference_profile: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算内容效用 R_utility ∈ [0, 1]。

        回答：这个视频值不值得被看？

        如果有用户偏好向量，计算匹配度；
        否则使用效用轴的加权平均。

        语义特征（10维）：
          [knowledge, practical, emotional, aesthetic, social, entertainment,
           novelty, cognitive_load, affective_load, narrative_complexity]
        """
        # 提取 6 维"纯收益"特征（不含代价维度）
        utility_feats = semantic_feats[:, :6]  # 前6维是纯收益

        if user_preference_profile is not None:
            # 用户-内容匹配：偏好向量与内容效用的点积
            # user_preference_profile ∈ [0, 1]，归一化
            pref_normalized = user_preference_profile / (user_preference_profile.sum(dim=-1, keepdim=True) + 1e-8)
            utility = (utility_feats * pref_normalized).sum(dim=-1)
        else:
            # 无偏好向量时，使用效用特征的平均
            utility = utility_feats.mean(dim=-1)

        return torch.clamp(utility, 0.0, 1.0)

    # ═══════════════════════════════════════════════════════════════
    # 维度 3：Debiased Gain (真实偏好增益)
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def calc_debiased_gain(
        standard_feedback: torch.Tensor,
        random_feedback: torch.Tensor,
        exposure_dependency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算真实偏好增益 R_auth ∈ [0, 1]。

        公式（对称差形式，避免分母接近零时数值爆炸）：
          R_auth = 0.5 + 0.5 * tanh((random - standard) / (random + standard + ε))

        - random > standard → 内容真有吸引力（不依赖曝光红利） → R_auth > 0.5
        - random ≈ standard → 中性 → R_auth ≈ 0.5
        - 当两个 feedback 都接近 0（无信号）时，分母 ε 主导，R_auth ≈ 0.5（中性）
          而非旧实现里 ratio=0.7 导致的常数偏置。
        """
        eps = 1e-3
        denom = random_feedback + standard_feedback + eps
        signed = (random_feedback - standard_feedback) / denom            # ∈ [-1, 1]
        debiased = 0.5 + 0.5 * torch.tanh(signed)

        if exposure_dependency is not None:
            debiased = debiased * (1.0 - exposure_dependency * 0.3)

        return torch.clamp(debiased, 0.0, 1.0)

    @staticmethod
    def estimate_feedback_from_signals(
        reward_dict: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        从交互信号估计综合反馈强度。

        用于 calc_debiased_gain 的输入。

        公式：
          feedback = 1.0*like + 1.5*long_view + 2.0*comment + 2.0*follow + 2.0*forward - 3.0*hate
        """
        B = reward_dict['is_like'].shape[0]
        device = reward_dict['is_like'].device

        feedback = (
            1.0 * reward_dict.get('is_like', torch.zeros(B, device=device)) +
            1.5 * reward_dict.get('long_view', torch.zeros(B, device=device)) +
            2.0 * reward_dict.get('is_comment', torch.zeros(B, device=device)) +
            2.0 * reward_dict.get('is_follow', torch.zeros(B, device=device)) +
            2.0 * reward_dict.get('is_forward', torch.zeros(B, device=device)) -
            3.0 * reward_dict.get('is_hate', torch.zeros(B, device=device))
        )
        return torch.clamp(feedback / 3.0, 0.0, 2.0)  # 归一化到 [0, 2]

    # ═══════════════════════════════════════════════════════════════
    # 维度 4：Cognitive Cost (认知代价)
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def calc_cognitive_cost(
        semantic_feats: torch.Tensor,
        cognitive_budget: torch.Tensor,
        user_affective_sensitivity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算认知代价 R_cost ∈ [0, 1]。

        回答：这个内容给用户带来了多少认知/情绪负担？

        代价来源：
          - 信息密度过高 (cognitive_load)
          - 理解门槛高 (narrative_complexity)
          - 情绪负担重 (affective_load)
          - 与用户当前认知预算不匹配

        公式：
          R_cost = mismatch + load + affective
          其中 mismatch = |cognitive_load - budget|
        """
        # 提取代价特征（7-9维）
        cognitive_load = semantic_feats[:, 7]
        narrative_complexity = semantic_feats[:, 9]
        affective_load = semantic_feats[:, 8]

        # 1. 认知不匹配度
        mismatch = torch.abs(cognitive_load - cognitive_budget)

        # 2. 内容复杂度代价
        complexity_cost = narrative_complexity * 0.5

        # 3. 情绪负担代价（如果有用户敏感度估计）
        affective_cost = affective_load
        if user_affective_sensitivity is not None:
            affective_cost = affective_load * (0.5 + user_affective_sensitivity)

        # 综合：归一化后加权
        # cognitive_load ∈ [0,1], mismatch ∈ [0,1], 其他 ∈ [0,1]
        raw_cost = 0.4 * mismatch + 0.3 * complexity_cost + 0.3 * affective_cost

        return torch.clamp(raw_cost, 0.0, 1.0)

    # ═══════════════════════════════════════════════════════════════
    # 综合 Reward
    # ═══════════════════════════════════════════════════════════════

    def forward(
        self,
        reward_dict: Dict[str, torch.Tensor],
        semantic_feats: torch.Tensor,
        cognitive_budget: torch.Tensor,
        user_preference_profile: Optional[torch.Tensor] = None,
        user_affective_sensitivity: Optional[torch.Tensor] = None,
        standard_feedback: Optional[torch.Tensor] = None,
        random_feedback: Optional[torch.Tensor] = None,
        exposure_dependency: Optional[torch.Tensor] = None,
        user_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算综合奖励。

        Args:
            reward_dict: 用户交互反馈字典
            semantic_feats: 视频语义特征 (B, 10) 或 (B, D)
            cognitive_budget: 用户认知预算 (B,) ∈ [0, 1]
            user_preference_profile: 用户偏好向量 (B, 6) 可选
            user_affective_sensitivity: 用户情绪敏感度 (B,) 可选
            standard_feedback: 推荐场景反馈 (B,) 可选
            random_feedback: 随机曝光反馈 (B,) 可选
            exposure_dependency: 内容曝光依赖 (B,) 可选
            user_emb: 用户 embedding (B, user_emb_dim) 可选

        Returns:
            total_reward: (B,)
            breakdown: 各维度分解字典
        """
        w1, w2, w3, w4 = self._get_weights()

        # 从 user_emb 推导个性化参数
        if self.use_user_features and user_emb is not None:
            if user_preference_profile is None:
                user_preference_profile = self.user_pref_net(user_emb)
            if user_affective_sensitivity is None:
                user_affective_sensitivity = self.user_affective_net(user_emb).squeeze(-1)

        # 维度1: Engagement
        engagement = self.calc_engagement(reward_dict)

        # 维度2: Utility
        utility = self.calc_utility(semantic_feats, user_preference_profile)

        # 维度3: Debiased Gain
        # fallback 路径说明：若未提供 random_feedback，w_auth 应临时置 0，
        # 否则旧实现 random = feedback × 0.7 会让这一维退化为常数偏置
        use_auth = (standard_feedback is not None and random_feedback is not None)
        if use_auth:
            debiased_gain = self.calc_debiased_gain(
                standard_feedback, random_feedback, exposure_dependency
            )
        else:
            debiased_gain = torch.zeros_like(engagement)

        # 维度4: Cognitive Cost
        cognitive_cost = self.calc_cognitive_cost(
            semantic_feats, cognitive_budget, user_affective_sensitivity
        )

        # 综合：R_total = w1*R_engage + w2*R_utility + w3*R_auth - w4*R_cost
        # fallback 时 w3 临时置 0，把权重按比例重分配给其他维度
        w3_eff = w3 if use_auth else torch.zeros_like(w3)
        w_sum = w1 + w2 + w3_eff + w4
        # 归一化以保持 reward 量纲稳定
        w1_n, w2_n, w3_n, w4_n = w1 / w_sum, w2 / w_sum, w3_eff / w_sum, w4 / w_sum
        total_reward = (
            w1_n * engagement +
            w2_n * utility +
            w3_n * debiased_gain -
            w4_n * cognitive_cost
        )

        # 添加权重熵正则化
        if self.training and self.use_learnable_weights:
            weight_reg = self.get_weight_entropy_reg()
            total_reward = total_reward + weight_reg

        breakdown = {
            'engagement': engagement.detach(),
            'utility': utility.detach(),
            'debiased_gain': debiased_gain.detach(),
            'cognitive_cost': cognitive_cost.detach(),
            'w_engage': w1,
            'w_utility': w2,
            'w_auth': w3,
            'w_cost': w4,
        }

        return total_reward, breakdown

    # ═══════════════════════════════════════════════════════════════
    # 简化版本（向后兼容）
    # ═══════════════════════════════════════════════════════════════

    def forward_simple(
        self,
        reward_dict: Dict[str, torch.Tensor],
        target_intrinsic_value: torch.Tensor,
        target_entropy: torch.Tensor,
        cognitive_capacity: torch.Tensor,
        e_rolling: torch.Tensor,
        user_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        简化版本：兼容旧的调用方式。

        使用内置的"伪语义特征"（从统计特征构造），
        并假设 debiased_gain = engagement * 0.5。
        """
        B = target_intrinsic_value.shape[0]
        device = target_intrinsic_value.device

        # 从现有特征构造伪语义特征（10维）
        # 前6维：效用 = intrinsic_value + 衍生
        utility_proxy = target_intrinsic_value.squeeze(-1).clamp(0.0, 1.0)
        pseudo_semantic = torch.zeros(B, 10, device=device)
        pseudo_semantic[:, 0] = utility_proxy  # knowledge
        pseudo_semantic[:, 1] = utility_proxy * 0.8  # practical
        pseudo_semantic[:, 2] = utility_proxy  # emotional
        pseudo_semantic[:, 5] = utility_proxy  # entertainment
        pseudo_semantic[:, 7] = target_entropy.squeeze(-1)  # cognitive_load = entropy
        pseudo_semantic[:, 8] = 0.3  # 固定 affective_load
        pseudo_semantic[:, 9] = target_entropy.squeeze(-1) * 0.5  # narrative_complexity

        # cognitive_budget = 认知容量
        cognitive_budget = (0.5 * cognitive_capacity + 0.5 * e_rolling).squeeze(-1).clamp(0.0, 1.0)

        # feedback 估计
        feedback = self.estimate_feedback_from_signals(reward_dict)

        # 调用完整 forward
        return self.forward(
            reward_dict=reward_dict,
            semantic_feats=pseudo_semantic,
            cognitive_budget=cognitive_budget,
            standard_feedback=feedback,
            random_feedback=feedback * 0.5,  # 保守估计
            user_emb=user_emb,
        )


# ═══════════════════════════════════════════════════════════════
# 旧版接口（向后兼容）
# ═══════════════════════════════════════════════════════════════

def calc_surprise(
    is_like, long_view, is_comment, is_follow, is_forward, is_hate, play_progress=None
) -> torch.Tensor:
    """
    向后兼容：旧版 surprise 计算。

    警告：这是"强正反馈强度"，不是真正的惊喜概念。
    新代码应使用 RewardModel.calc_engagement()。
    """
    discrete = (
        1.0 * is_like +
        1.5 * long_view +
        2.0 * is_comment +
        2.0 * is_follow +
        2.0 * is_forward -
        3.0 * is_hate
    )
    if play_progress is not None:
        continuous = torch.clamp(play_progress, 0.0, 1.5) * 0.5
    else:
        continuous = 0.0
    surprise = discrete + continuous
    return torch.clamp(surprise / 3.0, -1.0, 1.0)


def calc_value(intrinsic_value) -> torch.Tensor:
    """向后兼容：旧版 value 计算。"""
    return torch.clamp(intrinsic_value.squeeze(-1), 0.0, 1.0)


def calc_cognitive_match(target_entropy, cognitive_capacity, e_rolling) -> torch.Tensor:
    """
    向后兼容：旧版 cognitive_match 计算。

    警告：这只是简单的熵差，不够精细。
    新代码应使用 RewardModel.calc_cognitive_cost()。
    """
    capacity = 0.5 * cognitive_capacity + 0.5 * e_rolling
    mismatch = torch.abs(target_entropy - capacity)
    return -mismatch
