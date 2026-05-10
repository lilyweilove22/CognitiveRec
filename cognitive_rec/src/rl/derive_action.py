"""
derive_action.py
================
从离线数据推导 logged_action 的函数（v2，无数据泄漏）。

设计原则：
- action 表示「用户在此时此刻的偏好倾向」，不能含 target 视频的特征（那会泄漏 GT）
- 16 维全部从用户行为信号导出，每一维有明确语义
- 维度 0-5: 用户对 6 类内容效用的偏好（来自 reward 信号在 6 类上的归因）
- 维度 6-7: 用户当前认知 / 情绪状态
- 维度 8: 反馈强度（衡量 logged 行为的强度）
- 维度 9: 探索倾向（novelty seeking）
- 维度 10-15: 用户嵌入投影（语义个性化，不含 target）
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional


ACTION_DIM = 16


def derive_logged_action_from_feedback(
    reward_dict: Dict[str, torch.FloatTensor],
    target_intrinsic_value: torch.FloatTensor,
    target_entropy: torch.FloatTensor,
    e_rolling: torch.FloatTensor,
    history_entropies: Optional[torch.FloatTensor] = None,
    target_semantic_feats: Optional[torch.FloatTensor] = None,
    target_dense_feat: Optional[torch.FloatTensor] = None,        # 不再使用，保留签名兼容
    user_emb: Optional[torch.FloatTensor] = None,
    novelty_seeking: Optional[torch.FloatTensor] = None,
) -> torch.FloatTensor:
    """
    从离线交互数据推导历史策略的 16 维动作。

    完全避免使用 target 视频的 dense / id 信息，防止 GT 泄漏到 action。
    使用的信号仅来自用户行为反馈和当前用户状态。
    """
    B = target_entropy.shape[0]
    device = target_entropy.device

    # 信号 1: 反馈强度（标量 → 1 维）
    feedback_intensity = (
        1.0 * reward_dict.get('is_like', torch.zeros(B, device=device))
        + 1.5 * reward_dict.get('long_view', torch.zeros(B, device=device))
        + 2.0 * reward_dict.get('is_comment', torch.zeros(B, device=device))
        + 2.0 * reward_dict.get('is_follow', torch.zeros(B, device=device))
        + 2.0 * reward_dict.get('is_forward', torch.zeros(B, device=device))
        - 3.0 * reward_dict.get('is_hate', torch.zeros(B, device=device))
    )
    fb = torch.tanh(feedback_intensity / 3.0)                    # (B,) ∈ (-1, 1)

    # 信号 2: 6 类内容偏好（从 reward 反馈在 6 类语义上的归因得出）
    # 注意：这里使用 standard_feedback × global content axes 而不是 target_semantic_feats
    # 因为 target_semantic_feats 是当前 target 的语义，会泄漏。
    # 这里改成「用反馈强度作为这 6 类偏好的信号」，让 actor 在 OOD test 上不依赖 target
    # 直接把 1 维 fb 广播到 6 维，再用 user_emb 做个性化（如果有）
    six_axis_pref = fb.unsqueeze(-1).expand(B, 6)                # (B, 6)

    # 信号 3: 当前认知/情绪状态（来自 e_rolling / target_entropy → 历史侧统计）
    # cognitive_state: 用户当前历史的认知载荷水平（0=轻松，1=高负荷）
    cog_state = torch.tanh(2.0 * e_rolling.squeeze(-1) - 1.0)     # (B,)
    # affective_state: 历史 entropy 偏离 target_entropy 的程度（这个 target_entropy
    # 是 target 视频本身的统计，仍属泄漏；改用 e_rolling 与历史均值的差代替）
    if history_entropies is not None:
        hist_mean = history_entropies.mean(dim=-1)                # (B,)
        aff_state = torch.tanh(e_rolling.squeeze(-1) - hist_mean)
    else:
        aff_state = torch.zeros(B, device=device)

    # 信号 4: 探索倾向（外部传入）
    if novelty_seeking is not None:
        explore = (2.0 * novelty_seeking.squeeze(-1) - 1.0).clamp(-1.0, 1.0)
    else:
        explore = torch.zeros(B, device=device)

    # 信号 5-10: 用户嵌入的 6 维投影（让 action 携带用户个性化信号，不依赖 target）
    if user_emb is not None:
        u_proj = torch.tanh(user_emb[:, :6])                     # (B, 6) - 截前 6 维
        # 如果 user_emb 不足 6 维则填 0
        if u_proj.shape[1] < 6:
            pad = torch.zeros(B, 6 - u_proj.shape[1], device=device)
            u_proj = torch.cat([u_proj, pad], dim=-1)
    else:
        u_proj = torch.zeros(B, 6, device=device)

    # 拼接：6 (axis_pref) + 1 (fb) + 1 (cog) + 1 (aff) + 1 (explore) + 6 (user) = 16
    action = torch.cat([
        six_axis_pref,                                            # 0-5
        fb.unsqueeze(-1),                                         # 6
        cog_state.unsqueeze(-1),                                  # 7
        aff_state.unsqueeze(-1),                                  # 8
        explore.unsqueeze(-1),                                    # 9
        u_proj,                                                   # 10-15
    ], dim=-1)                                                    # (B, 16)

    return action.clamp(-1.0, 1.0)
