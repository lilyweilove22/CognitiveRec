"""
agent.py
========
离线强化学习 Agent：CQL (Conservative Q-Learning) + Behavior Cloning + ASA。

架构：
  - Actor       : s_t → a_t ∈ R⁶ (混合动作：3 ranking + 3 control)
  - Critic      : Twin Q-Network, (s_t, a_t) → Q(s_t, a_t)
  - ASAPredictor: (s_t, a_t, r_t) → ŝ_{t+1}
  - BC Module   : Behavior Cloning 约束，防止 OOD 偏移

CQL Loss:
  L_CQL = E[(Q(s,a) - target)²] + α · (logsumexp(Q(s, ã)) - Q(s, a_logged))

Actor Loss:
  L_Actor = -E[Q(s, π(s))] + λ_BC · L_BC

ASA Loss:
  L_ASA = ||ŝ_{t+1} - s_{t+1}||²
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict
from collections import deque
import random
import copy

from cognitive_rec.src.rl.networks import Actor, Critic, ASAPredictor, BehaviorCloning


class OfflineRLAgent(nn.Module):
    """
    离线 RL Agent：CQL + BC + ASA。

    训练流程：
      1. 采样 batch → 计算 state/reward
      2. Critic 更新 (CQL + Bellman)
      3. Actor 更新 (PG + BC)
      4. ASA 更新
      5. Target 软更新
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 16,
        hidden_dim: int = 256,
        n_ranking_dims: int = 16,
        cql_alpha: float = 0.5,     # kept for API compat
        bc_lambda: float = 0.3,     # ↓ 弱化 BC，让 PG 主导
        asa_lambda: float = 0.0,    # 关闭 ASA
        gamma: float = 0.9,
        tau: float = 0.005,
        lr_actor: float = 1e-4,
        lr_critic: float = 3e-4,
        device: str = 'cpu',
        crr_beta: float = 0.5,
        use_pg: bool = True,
        pg_weight: float = 1.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_ranking_dims = n_ranking_dims
        self.n_control_dims = action_dim - n_ranking_dims
        self.bc_lambda = bc_lambda
        self.asa_lambda = asa_lambda
        self.gamma = gamma
        self.tau = tau
        self.device = device
        self.crr_beta = crr_beta
        self.use_pg = use_pg
        self.pg_weight = pg_weight

        # 网络: BC Module (policy), Twin Q, Value, ASA
        # CRR uses BC module as policy: actor(s) = bc_module(s)[0] (Gaussian mean)
        self.bc_module = BehaviorCloning(
            state_dim, n_ranking_bins=10, n_control_bins=5,
            n_ranking_dims=n_ranking_dims, n_control_dims=self.n_control_dims
        ).to(device)
        self.critic = Critic(state_dim, action_dim, hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        self.v_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        ).to(device)
        self.v_target = copy.deepcopy(self.v_net).to(device)
        self.asa = ASAPredictor(state_dim, action_dim, hidden_dim).to(device)

        for p in self.critic_target.parameters(): p.requires_grad = False
        for p in self.v_target.parameters(): p.requires_grad = False

        # Optimizers: BC module IS the policy (actor)
        # Critic / V 用 AdamW + 小 weight decay 抑制 Q 表达发散；
        # actor / asa 保持 Adam（policy 不能被 wd 拉向零）。
        self.actor_opt = torch.optim.Adam(self.bc_module.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=lr_critic, weight_decay=1e-4,
        )
        self.v_opt = torch.optim.AdamW(
            self.v_net.parameters(), lr=lr_critic, weight_decay=1e-4,
        )
        self.asa_opt = torch.optim.Adam(self.asa.parameters(), lr=lr_critic)
        self.bc_opt = self.actor_opt  # same optimizer, BC module = policy

        # Replay Buffer
        self.replay_buffer: deque = deque(maxlen=200000)
        self._buffer_hits = 0  # 命中次数（用于监控 buffer 使用率）
        self._buffer_misses = 0  # 未命中次数

    # ── Buffer 操作 ──────────────────────────────────────────────

    def get_buffer_stats(self) -> Dict[str, float]:
        """获取 Replay Buffer 使用统计。"""
        total = self._buffer_hits + self._buffer_misses
        if total == 0:
            return {'buffer_size': len(self.replay_buffer), 'hit_rate': 0.0}
        return {
            'buffer_size': len(self.replay_buffer),
            'buffer_capacity': self.replay_buffer.maxlen,
            'buffer_usage': len(self.replay_buffer) / self.replay_buffer.maxlen,
            'hit_rate': self._buffer_hits / total,
        }

    def add_transition(self, state: np.ndarray, action: np.ndarray,
                       reward: float, next_state: np.ndarray, done: bool):
        # 检查是否覆盖旧数据
        if len(self.replay_buffer) >= self.replay_buffer.maxlen:
            self._buffer_misses += 1
        else:
            self._buffer_hits += 1

        self.replay_buffer.append({
            'state': state.astype(np.float32),
            'action': action.astype(np.float32),
            'reward': float(reward),
            'next_state': next_state.astype(np.float32),
            'done': float(done),
        })

    def add_batch(self, states: torch.Tensor, actions: torch.Tensor,
                  rewards: torch.Tensor, next_states: torch.Tensor):
        """
        批量添加 transition（避免逐条 numpy 转换的瓶颈）。

        直接将 Tensor 展开为 numpy 数组一次性 extend，比逐条 add_transition 快 10-50x。
        """
        batch_size = states.shape[0]

        # 统计 buffer 使用情况
        current_size = len(self.replay_buffer)
        if current_size + batch_size > self.replay_buffer.maxlen:
            overflow = current_size + batch_size - self.replay_buffer.maxlen
            self._buffer_misses += min(overflow, batch_size)
            self._buffer_hits += max(0, batch_size - overflow)
        else:
            self._buffer_hits += batch_size

        states_np = states.detach().cpu().numpy()
        actions_np = actions.detach().cpu().numpy()
        rewards_np = rewards.detach().cpu().numpy()
        next_states_np = next_states.detach().cpu().numpy()

        entries = [
            {
                'state': states_np[i],
                'action': actions_np[i],
                'reward': float(rewards_np[i].flat[0]),
                'next_state': next_states_np[i],
                'done': 0.0,
            }
            for i in range(batch_size)
        ]
        self.replay_buffer.extend(entries)

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        batch = random.sample(self.replay_buffer, min(len(self.replay_buffer), batch_size))
        return {
            'state': torch.FloatTensor(np.array([b['state'] for b in batch])).to(self.device),
            'action': torch.FloatTensor(np.array([b['action'] for b in batch])).to(self.device),
            'reward': torch.FloatTensor([b['reward'] for b in batch]).unsqueeze(1).to(self.device),
            'next_state': torch.FloatTensor(np.array([b['next_state'] for b in batch])).to(self.device),
            'done': torch.FloatTensor([b['done'] for b in batch]).unsqueeze(1).to(self.device),
        }

    def _soft_update_target(self):
        for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(self.v_target.parameters(), self.v_net.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    # ── CRR 训练步骤 ──────────────────────────────────────────

    def update_critic(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        CRR Critic 更新:
          Q: MSE(Q(s,a), r + γ·V(s'))  — standard TD, no CQL needed
          V: MSE(V(s), min(Q1,Q2)(s, π(s)))  — value from policy action
        """
        state = batch['state']
        action = batch['action']
        reward = batch['reward']
        next_state = batch['next_state']
        done = batch['done']

        # ── Q update (TD) ────────────────────────────────────
        with torch.no_grad():
            v_next = self.v_target(next_state)
            target_q = reward + (1 - done) * self.gamma * v_next
            q_clip = 1.0 / max(1.0 - self.gamma, 1e-3)
            target_q = target_q.clamp(-q_clip, q_clip)

        curr_q1, curr_q2 = self.critic(state, action)
        q1_loss = F.mse_loss(curr_q1, target_q)
        q2_loss = F.mse_loss(curr_q2, target_q)
        bellman_loss = q1_loss + q2_loss

        # ── Critic exploration: train Q on perturbed actions ────
        # Add small noise to logged actions so Critic learns local Q surface.
        # This gives Actor meaningful ∂Q/∂a gradients near logged actions.
        noise = 0.05 * torch.randn_like(action)
        perturbed_action = (action + noise).clamp(-1.0, 1.0)
        with torch.no_grad():
            perturbed_target = reward + (1 - done) * self.gamma * self.v_target(next_state)
            perturbed_target = perturbed_target.clamp(-q_clip, q_clip)
        pq1, pq2 = self.critic(state, perturbed_action)
        explore_loss = F.mse_loss(pq1, perturbed_target) + F.mse_loss(pq2, perturbed_target)

        total_q_loss = bellman_loss + 0.3 * explore_loss

        self.critic_opt.zero_grad()
        total_q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        # ── V update (MSE to min Q on policy action) ──────────
        with torch.no_grad():
            policy_action = self.get_action(state)
            q1_pi, q2_pi = self.critic(state, policy_action)
            q_pi = torch.min(q1_pi, q2_pi)

        v_pred = self.v_net(state)
        v_loss = F.mse_loss(v_pred, q_pi)

        self.v_opt.zero_grad()
        v_loss.backward()
        nn.utils.clip_grad_norm_(self.v_net.parameters(), 1.0)
        self.v_opt.step()

        return {
            'q1_loss': q1_loss.item(),
            'q2_loss': q2_loss.item(),
            'bellman': bellman_loss.item(),
            'v_loss': v_loss.item(),
            'cql': 0.0,  # CRR has no CQL term
            'q1_mean': curr_q1.mean().item(),
            'target_q': target_q.mean().item(),
        }

    def update_actor(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Actor 更新: CRR-exp + 弱 BC + PG
          L = crr_loss + λ_BC · bc_loss + λ_PG · pg_loss
          其中：
            crr_loss = E[w(s,a) · NLL(a|s)],  w = exp(A/β)
            bc_loss  = E[NLL(a|s)]            标准 BC 兜底
            pg_loss  = -E[Q(s, π(s))]         策略改进

        当前数据集 logged_action 已无 GT 泄漏（v2 derive_action），
        所以 BC 可以弱化，PG 真正发挥作用。
        """
        state = batch['state']
        logged_action = batch['action']

        # ── advantage weight (CRR) ─────────────────────────
        with torch.no_grad():
            q1, q2 = self.critic(state, logged_action)
            q_val = torch.min(q1, q2)
            v_val = self.v_net(state)
            advantage = q_val - v_val
            crr_weight = torch.exp(advantage / self.crr_beta).clamp(0.01, 50.0)

        # ── BC NLL (per-sample) ─────────────────────────
        bc_nll_per_sample = self.bc_module.calc_bc_loss(
            state, logged_action, reduction='none',
        )                                                                # (B,)
        crr_loss = (crr_weight.detach().squeeze(-1) * bc_nll_per_sample).mean()
        bc_loss = bc_nll_per_sample.mean()

        # ── PG loss: -E[Q(s, π(s))] ─────────────────────
        pg_loss = torch.zeros((), device=state.device)
        if self.use_pg:
            policy_action = self.get_action(state)                       # 通过 bc_module mean
            q1_pi, q2_pi = self.critic(state, policy_action)
            q_pi = torch.min(q1_pi, q2_pi)
            pg_loss = -q_pi.mean()

        total_loss = crr_loss + self.bc_lambda * bc_loss + self.pg_weight * pg_loss

        self.actor_opt.zero_grad()
        total_loss.backward()
        grad_norm_actor = nn.utils.clip_grad_norm_(self.bc_module.parameters(), 5.0).item()
        self.actor_opt.step()

        return {
            'pg_loss': pg_loss.item(),
            'crr_loss': crr_loss.item(),
            'bc_loss': bc_loss.item(),
            'actor_loss': total_loss.item(),
            'actor_grad_norm': grad_norm_actor,
            'bc_lambda_curr': self.bc_lambda,
            'crr_weight_mean': crr_weight.mean().item(),
            'advantage_mean': advantage.mean().item(),
        }

    def update_asa(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """ASA 更新: 状态预测 MSE。"""
        next_state_pred = self.asa(batch['state'], batch['action'], batch['reward'])
        asa_loss = F.mse_loss(next_state_pred, batch['next_state'])

        self.asa_opt.zero_grad()
        asa_loss.backward()
        nn.utils.clip_grad_norm_(self.asa.parameters(), 1.0)
        self.asa_opt.step()
        return {'asa_loss': asa_loss.item()}

    def update_bc(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """单独更新 BC 模块（预训练用）。"""
        bc_loss = self.bc_module.calc_bc_loss(batch['state'], batch['action'])
        self.bc_opt.zero_grad()
        bc_loss.backward()
        self.bc_opt.step()
        return {'bc_loss': bc_loss.item()}

    def train_step(self, batch_size: int) -> Dict[str, float]:
        """Training: Q→V→Actor (CRR + BC + PG) → Target soft update"""
        if len(self.replay_buffer) < batch_size:
            return {}
        batch = self.sample_batch(batch_size)
        metrics = {}
        metrics.update(self.update_critic(batch))   # Q + V
        metrics.update(self.update_actor(batch))     # CRR + BC + PG
        # ASA 已禁用（asa_lambda=0），跳过
        self._soft_update_target()
        return metrics

    # ── Actor property (BC module mean) ─────────────────────────
    def get_action(self, state: torch.Tensor) -> torch.Tensor:
        """CRR policy: BC module Gaussian mean"""
        mean, _ = self.bc_module(state)
        return mean

    # ── 推理 ─────────────────────────────────────────────────────
    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> np.ndarray:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        return self.get_action(state_t).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def predict_next_state(self, state: np.ndarray, action: np.ndarray,
                           reward: float) -> np.ndarray:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        reward_t = torch.FloatTensor([[reward]]).to(self.device)
        return self.asa(state_t, action_t, reward_t).squeeze(0).cpu().numpy()
