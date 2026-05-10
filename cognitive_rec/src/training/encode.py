"""
encode.py
=========
从 batch 中编码 state、计算 reward、推导 logged_action 的函数。

支持新的四维 Reward 系统：
  - engagement: 即时投入度
  - utility: 内容效用（基于 10 维语义特征）
  - debiased_gain: 真实偏好增益（基于去偏特征）
  - cognitive_cost: 认知代价
"""

import torch
from contextlib import nullcontext
from typing import Tuple

from cognitive_rec.src.models.state_encoder import TransformerStateEncoder
from cognitive_rec.src.models.reward_func import RewardModel
from cognitive_rec.src.rl.derive_action import derive_logged_action_from_feedback


# AMP 全局开关：主训练脚本可设为 True。A100 上 bf16 比 fp16 更稳定，无需 GradScaler。
USE_AMP_BF16 = False


def _amp_ctx(device: str):
    if USE_AMP_BF16 and device == 'cuda' and torch.cuda.is_available() \
            and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def _build_next_history(
    history_ids: torch.Tensor,
    history_mask: torch.Tensor,
    history_feats: torch.Tensor,
    history_entropies: torch.Tensor,
    target_id: torch.Tensor,
    target_dense: torch.Tensor,
    target_entropy: torch.Tensor,
):
    """
    构造 next-step 的 history：把当前 target 作为最近一次交互追加到历史窗口。

    具体：next_history = shift_left(current_history) + [current_target]
    - 丢弃最老一位（左侧 padding 会被自然推出）
    - 右侧补入 current target

    这样 s_{t+1} = encoder(next_history) 才是真正的下一时刻状态。
    """
    B, N = history_ids.shape

    # shift left by 1 + append target
    next_ids = torch.cat([history_ids[:, 1:], target_id.unsqueeze(-1)], dim=1)
    next_mask = torch.cat([history_mask[:, 1:], torch.ones(B, 1, device=history_mask.device)], dim=1)
    next_feats = torch.cat([history_feats[:, 1:, :], target_dense.unsqueeze(1)], dim=1)
    next_entropies = torch.cat([history_entropies[:, 1:], target_entropy.view(B, 1)], dim=1)

    return next_ids, next_mask, next_feats, next_entropies


def _compute_e_rolling(entropies: torch.Tensor, mask: torch.Tensor, half_life: int = 10) -> torch.Tensor:
    """按 mask 有效位置加权计算指数衰减平均（与 dataset.exponential_decay_weights 一致）。"""
    B, N = entropies.shape
    device = entropies.device
    idx = torch.arange(N, device=device).float()
    decay = torch.log(torch.tensor(2.0, device=device)) / half_life
    weights = torch.exp(-decay * (N - 1 - idx))  # (N,)
    weights = weights.unsqueeze(0) * mask  # (B, N) mask out padding
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    return (weights * entropies).sum(dim=1, keepdim=True)  # (B, 1)


def encode_states_and_rewards(
    batch: dict,
    state_encoder: TransformerStateEncoder,
    reward_model: RewardModel,
    device: str,
    semantic_net=None,  # VideoSemanticNet (可训练)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    编码 state, next_state, reward, logged_action。

    语义特征由 VideoSemanticNet 从 target video dense 特征实时提取，
    可实现端到端梯度更新。
    """
    history_ids   = batch['history_video_ids'].to(device)
    history_mask  = batch['history_mask'].to(device)
    history_feats = batch['history_video_feats'].to(device)
    history_entropies = batch['history_entropies'].to(device)
    history_behaviors = batch.get('history_behaviors', None)
    if history_behaviors is not None:
        history_behaviors = history_behaviors.to(device)
    e_rolling     = batch['e_rolling'].to(device)

    target_id = batch['target_video_id'].to(device)
    target_dense = batch['target_video_dense_feat'].to(device)
    target_entropy = batch['target_entropy'].to(device)
    target_intrinsic_value = batch['target_intrinsic_value'].to(device)
    cognitive_capacity = batch['cognitive_capacity'].to(device)
    reward_dict = {k: v.to(device) for k, v in batch['reward_dict'].items()}

    user_demographic = batch.get('user_demographic', None)
    user_onehot = batch.get('user_onehot', None)
    if user_demographic is not None:
        user_demographic = user_demographic.to(device)
    if user_onehot is not None:
        user_onehot = user_onehot.to(device)

    # ── 语义特征 (VideoSemanticNet, 可训练) ──────────────────
    if semantic_net is not None:
        target_dense = torch.nan_to_num(target_dense, nan=0.0)
        target_semantic = semantic_net(target_dense)  # (B, 10)
    else:
        # fallback: 从 batch 中取预计算的语义特征
        target_semantic = batch.get('target_semantic_feats', None)
        if target_semantic is not None:
            target_semantic = target_semantic.to(device)
        else:
            target_semantic = torch.zeros(
                history_ids.shape[0], 10, device=device,
            )

    # ── 当前 state (含语义特征) ────────────────────────────
    # state_encoder 占据 forward 主要算力，包 autocast(bf16) 提速 ~50%；
    # 输出转回 fp32 让下游 RL/critic 在精确精度下更新。
    with _amp_ctx(device):
        state, _ = state_encoder(
            history_ids, history_mask, history_feats, e_rolling,
            target_semantic_feats=target_semantic,
            user_demographic=user_demographic, user_onehot=user_onehot,
            history_behaviors=history_behaviors,
        )
    state = state.float()

    # ── next_state: history 左移 + 追加 target ──────────────
    next_ids, next_mask, next_feats, next_entropies = _build_next_history(
        history_ids, history_mask, history_feats, history_entropies,
        target_id, target_dense, target_entropy,
    )
    # next_state 的 history_behaviors：左移 + 追加当前 target 的反馈
    next_behaviors = None
    if history_behaviors is not None:
        B = history_ids.shape[0]
        # 当前 target 的 7 维行为：与 dataset 构造保持顺序一致
        cur = torch.stack([
            reward_dict.get('is_click', torch.zeros(B, device=device)),
            reward_dict.get('is_like', torch.zeros(B, device=device)),
            reward_dict.get('is_follow', torch.zeros(B, device=device)),
            reward_dict.get('is_comment', torch.zeros(B, device=device)),
            reward_dict.get('is_forward', torch.zeros(B, device=device)),
            reward_dict.get('long_view', torch.zeros(B, device=device)),
            torch.clamp(
                reward_dict.get('play_time_ms', torch.zeros(B, device=device)) /
                reward_dict.get('duration_ms', torch.full((B,), 1e4, device=device)).clamp(min=100.0),
                0.0, 1.5,
            ) / 1.5,
        ], dim=-1)  # (B, 7)
        next_behaviors = torch.cat([history_behaviors[:, 1:, :], cur.unsqueeze(1)], dim=1)
    next_e_rolling = _compute_e_rolling(next_entropies, next_mask)
    # next_state 也用 target_semantic（近似：下一状态语义 = 当前 target 语义）
    with _amp_ctx(device):
        next_state, _ = state_encoder(
            next_ids, next_mask, next_feats, next_e_rolling,
            target_semantic_feats=target_semantic.detach() if semantic_net is not None else target_semantic,
            user_demographic=user_demographic, user_onehot=user_onehot,
            history_behaviors=next_behaviors,
        )
    next_state = next_state.float()

    # ── user embedding ──────────────────────────────────────
    user_emb = None
    if state_encoder.use_user_features and user_demographic is not None and user_onehot is not None:
        user_emb = state_encoder.user_encoder(user_demographic, user_onehot)

    # ── Reward ──────────────────────────────────────────────
    # 不再用 standard*0.5 假装 random_feedback；那样 debiased_gain 永远≈0.5
    # （详见 reward_func 的 fallback 处理：w_auth 临时置 0 并把权重重分配）
    standard_feedback = estimate_feedback(reward_dict)
    total_reward, _ = reward_model(
        reward_dict=reward_dict,
        semantic_feats=target_semantic,
        cognitive_budget=cognitive_capacity.squeeze(-1),
        standard_feedback=standard_feedback,
        random_feedback=None,
        user_emb=user_emb,
    )

    # ── logged action（v2: 16 维语义化，无 GT 泄漏） ─────
    novelty_seeking = batch.get('novelty_seeking_score', None)
    if novelty_seeking is not None:
        novelty_seeking = novelty_seeking.to(device)
    logged_act = derive_logged_action_from_feedback(
        reward_dict=reward_dict,
        target_intrinsic_value=target_intrinsic_value,
        target_entropy=target_entropy,
        e_rolling=e_rolling,
        history_entropies=history_entropies,
        target_semantic_feats=target_semantic,
        target_dense_feat=None,                # 不再使用，避免泄漏
        user_emb=user_emb,
        novelty_seeking=novelty_seeking,
    )

    return state, next_state.detach(), total_reward.unsqueeze(-1), logged_act


def estimate_feedback(reward_dict: dict) -> torch.Tensor:
    """
    从交互信号估计综合反馈强度。

    用于 calc_debiased_gain 的输入。
    """
    device = reward_dict['is_like'].device
    B = reward_dict['is_like'].shape[0]

    feedback = (
        1.0 * reward_dict.get('is_like', torch.zeros(B, device=device)) +
        1.5 * reward_dict.get('long_view', torch.zeros(B, device=device)) +
        2.0 * reward_dict.get('is_comment', torch.zeros(B, device=device)) +
        2.0 * reward_dict.get('is_follow', torch.zeros(B, device=device)) +
        2.0 * reward_dict.get('is_forward', torch.zeros(B, device=device)) -
        3.0 * reward_dict.get('is_hate', torch.zeros(B, device=device))
    )
    return torch.clamp(feedback / 3.0, 0.0, 2.0)
