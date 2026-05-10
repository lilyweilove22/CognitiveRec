"""
run_ablations.py
================
对照实验运行脚本：训练四个对照方案并汇总训练稳定性指标。

四个对照方案：
  1. supervised : 监督学习基线（Transformer 状态编码器 + 下一交互预测）
  2. bc_only    : 仅行为克隆 (BC) 学习日志策略
  3. cql_only   : Actor-Critic + CQL 正则（关闭 BC、ASA）
  4. full       : CQL + BC + ASA（完整模型）

输出：
  - cognitive_rec/experiments/results/<variant>/history.json
  - cognitive_rec/experiments/results/<variant>/eval.json
  - cognitive_rec/experiments/results/summary.json
"""

import os
import sys
import json
import time
import math
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cognitive_rec.src.config import get_default_configs
from cognitive_rec.src.data.data_utils import build_datasets_and_loaders
from cognitive_rec.src.models.state_encoder import TransformerStateEncoder
from cognitive_rec.src.models.reward_func import RewardModel
from cognitive_rec.src.rl.agent import OfflineRLAgent
from cognitive_rec.src.training.encode import encode_states_and_rewards


RESULTS_DIR = PROJECT_ROOT / 'cognitive_rec' / 'experiments' / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_path: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def build_models(num_items: int, enc_cfg, user_cfg, rew_cfg, rl_cfg, device):
    state_dim = enc_cfg.state_dim
    state_encoder = TransformerStateEncoder(
        num_items=num_items,
        d_model=enc_cfg.d_model,
        n_heads=enc_cfg.n_heads,
        n_layers=enc_cfg.n_layers,
        d_ff=enc_cfg.d_ff,
        dropout=enc_cfg.dropout,
        max_seq_len=enc_cfg.max_seq_len,
        video_feat_dim=enc_cfg.video_feat_dim,
        semantic_dim=enc_cfg.semantic_dim,
        use_user_features=enc_cfg.use_user_features,
        user_emb_dim=enc_cfg.user_emb_dim,
        demographic_dim=user_cfg.demographic_dim,
        onehot_dim=user_cfg.onehot_dim,
    ).to(device)

    reward_model = RewardModel(
        w_engage=rew_cfg.w_engage,
        w_utility=rew_cfg.w_utility,
        w_auth=rew_cfg.w_auth,
        w_cost=rew_cfg.w_cost,
        use_learnable_weights=rew_cfg.use_learnable_weights,
        use_user_features=enc_cfg.use_user_features,
        user_emb_dim=enc_cfg.user_emb_dim,
    ).to(device)

    agent = OfflineRLAgent(
        state_dim=state_dim,
        action_dim=rl_cfg.action_dim,
        hidden_dim=rl_cfg.hidden_dim,
        n_ranking_dims=rl_cfg.n_ranking_dims,
        cql_alpha=rl_cfg.cql_alpha,
        bc_lambda=rl_cfg.bc_lambda,
        asa_lambda=rl_cfg.asa_lambda,
        gamma=rl_cfg.gamma,
        tau=rl_cfg.tau,
        lr_actor=rl_cfg.lr_actor,
        lr_critic=rl_cfg.lr_critic,
        crr_beta=getattr(rl_cfg, 'crr_beta', 0.5),
        use_pg=getattr(rl_cfg, 'use_pg', True),
        pg_weight=getattr(rl_cfg, 'pg_weight', 1.0),
        device=device,
    ).to(device)

    # VideoSemanticNet: 可训练的神经网络语义提取器
    from cognitive_rec.src.models.video_semantic_net import VideoSemanticNet
    semantic_net = VideoSemanticNet(
        input_dim=enc_cfg.video_feat_dim,
        semantic_dim=10,  # always 10 for reward computation
        hidden_dim=32,
    ).to(device)

    # ActionModulationNet: action → query modulation (强耦合 scoring)
    from cognitive_rec.src.models.action_modulation import ActionModulationNet
    action_mod_net = ActionModulationNet(
        action_dim=rl_cfg.action_dim,
        d_model=enc_cfg.d_model,
        hidden_dim=32,
    ).to(device)

    # MultiTaskHeads（M3）：在 state 上的辅助监督
    from cognitive_rec.src.models.auxiliary_heads import MultiTaskHeads
    multitask_heads = MultiTaskHeads(
        state_dim=state_dim, hidden_dim=64, use_uncertainty=True,
    ).to(device)

    return state_encoder, reward_model, agent, semantic_net, action_mod_net, multitask_heads


def safe_mean(values: List[float]) -> float:
    arr = np.array([v for v in values if v is not None and not math.isnan(v)])
    return float(arr.mean()) if arr.size else float('nan')


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────
# 训练循环：监督学习基线（双塔召回 + sampled softmax）
# ─────────────────────────────────────────────────────────────────

class NextItemTwoTower(nn.Module):
    """
    双塔召回结构：state → 投影到 item embedding 空间，与 item embedding 做内积打分。

    相比 NextItemHead 的 50K-way softmax：
      - 复用 state_encoder.item_embedding（参数共享，缓解长尾）
      - 用 sampled softmax（1024 负样本）训练，减少 50× 计算量
      - 验证时计算 Recall@10、NDCG@10、Top-K 排序质量
    """

    def __init__(self, state_dim: int, item_emb_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(state_dim, item_emb_dim),
            nn.LayerNorm(item_emb_dim),
        )

    def query(self, state: torch.Tensor) -> torch.Tensor:
        """state → query embedding."""
        return self.proj(state)

    def score(self, state: torch.Tensor, item_emb: torch.Tensor) -> torch.Tensor:
        """计算 (B, V) 或 (B, K) 的打分矩阵。"""
        q = self.query(state)
        return q @ item_emb.t()


def _sampled_softmax_loss(
    query: torch.Tensor,            # (B, D)
    pos_emb: torch.Tensor,           # (B, D)
    neg_emb: torch.Tensor,           # (n_neg, D)
) -> torch.Tensor:
    """sampled softmax cross-entropy（pos 与 batch 共享 neg 集合）。"""
    pos_logits = (query * pos_emb).sum(dim=-1, keepdim=True)   # (B, 1)
    neg_logits = query @ neg_emb.t()                            # (B, n_neg)
    logits = torch.cat([pos_logits, neg_logits], dim=-1)        # (B, 1+n_neg)
    target = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
    return F.cross_entropy(logits, target)


def _topk_metrics(scores: torch.Tensor, target: torch.Tensor, k: int = 10):
    """Recall@K / NDCG@K（target 为单个 ground-truth item）。"""
    topk_idx = scores.topk(k, dim=-1).indices  # (B, K)
    hits = (topk_idx == target.unsqueeze(-1)).float()  # (B, K)
    recall = hits.sum(dim=-1).mean().item()
    # NDCG@K：DCG = 1/log2(rank+2) 当命中
    ranks = torch.arange(k, device=scores.device).float()
    discounts = 1.0 / torch.log2(ranks + 2.0)
    ndcg = (hits * discounts).sum(dim=-1).mean().item()
    return recall, ndcg


def _ranking_metrics(scores: torch.Tensor, target: torch.Tensor,
                     ks=(5, 10, 20)) -> Dict[str, float]:
    """
    多档 Top-K 指标 + MRR。

    单 ground-truth 设定下：
      - HR@K = Recall@K = (target 是否进入 top-K)
      - NDCG@K = 1/log2(rank+2) when hit, else 0
      - MRR    = 1 / (rank of target + 1)，全候选池上计算（不截断）

    Args:
        scores: (B, C) 候选打分，target 为单个 item id (in [0, C))
        target: (B,) 每行的 ground-truth 列索引

    Returns:
        dict: {hr@5, hr@10, hr@20, ndcg@5, ndcg@10, ndcg@20, mrr}
    """
    B, C = scores.shape
    device = scores.device
    out: Dict[str, float] = {}

    # 全候选池排名（descending），用于 MRR：
    # rank_of_target = (其它得分严格高于 target_score 的数量) ；ties 用 ≥ 修正可选
    target_score = scores.gather(1, target.unsqueeze(-1))                  # (B, 1)
    higher = (scores > target_score).sum(dim=-1).float()                   # (B,)
    rank = higher  # 0-indexed
    out['mrr'] = (1.0 / (rank + 1.0)).mean().item()

    # 多 K：HR (= Recall, 单 GT) + NDCG
    max_k = min(max(ks), C)
    topk_idx = scores.topk(max_k, dim=-1).indices                          # (B, max_k)
    hits_full = (topk_idx == target.unsqueeze(-1)).float()                 # (B, max_k)
    log_disc = 1.0 / torch.log2(torch.arange(max_k, device=device).float() + 2.0)

    for k in ks:
        if k > C:
            continue
        hits_k = hits_full[:, :k]
        out[f'hr@{k}'] = hits_k.sum(dim=-1).mean().item()
        out[f'ndcg@{k}'] = (hits_k * log_disc[:k]).sum(dim=-1).mean().item()
    return out


def _build_candidate_pool(
    target_id: torch.Tensor, num_items: int, n_negatives: int = 99,
    item_pop_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    重排任务的候选池构造：每个样本 1 个正样本 + n_negatives 个负样本。

    若提供 item_pop_logits（log popularity），按 popularity^0.75 概率采样
    （word2vec 经典技巧；推荐系统中作为 hard negative）；否则均匀采样。
    """
    B = target_id.shape[0]
    device = target_id.device
    if item_pop_logits is not None:
        # 0.75 power-law sampling，避开 padding=0
        probs = torch.softmax(item_pop_logits.to(device), dim=0)
        # padding=0 概率置 0，重新归一化
        probs = probs.clone()
        probs[0] = 0
        probs = probs / probs.sum().clamp(min=1e-12)
        negs = torch.multinomial(probs, B * n_negatives, replacement=True).view(B, n_negatives)
    else:
        negs = torch.randint(1, num_items, (B, n_negatives), device=device)
    candidates = torch.cat([target_id.unsqueeze(-1), negs], dim=-1)  # (B, 1+N)
    return candidates


def _rerank_topk_metrics(
    candidate_scores: torch.Tensor,  # (B, 1+N)，position 0 是 ground truth
    k: int = 10,
):
    """重排任务下的 Recall@K / NDCG@K，target 永远在 position 0。"""
    B = candidate_scores.shape[0]
    device = candidate_scores.device
    target = torch.zeros(B, dtype=torch.long, device=device)
    return _topk_metrics(candidate_scores, target, k=k)


def train_supervised(
    state_encoder, reward_model, train_loader, val_loader,
    num_items: int, device: str, epochs: int, logger: logging.Logger,
    n_neg: int = 1024, early_stopping_patience: int = 5,
    n_rerank_neg: int = 99, semantic_net=None, action_mod_net=None,
) -> Dict:
    """监督学习基线（P2 重排版）：双塔召回训练 + 100 候选池重排评估。"""
    state_dim = state_encoder.state_dim
    item_emb_dim = state_encoder.d_model
    head = NextItemTwoTower(state_dim, item_emb_dim).to(device)
    optim = torch.optim.Adam(
        list(state_encoder.parameters()) + list(head.parameters()), lr=3e-4,
    )

    history = []
    best_recall = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        state_encoder.train(); head.train()
        epoch_loss, n = 0.0, 0

        for batch in train_loader:
            state, _, _, _ = encode_states_and_rewards(
                batch, state_encoder, reward_model, device, semantic_net=semantic_net,
            )
            target = batch['target_video_id'].to(device)
            neg_idx = torch.randint(1, num_items, (n_neg,), device=device)
            neg_emb = state_encoder.item_embedding(neg_idx)
            pos_emb = state_encoder.item_embedding(target)

            query = head.query(state)
            loss = _sampled_softmax_loss(query, pos_emb, neg_emb)

            optim.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(
                list(state_encoder.parameters()) + list(head.parameters()), 1.0,
            )
            optim.step()

            epoch_loss += loss.item()
            n += 1

        train_loss = epoch_loss / max(n, 1)

        # eval：100 候选重排（1 pos + 99 neg）
        state_encoder.eval(); head.eval()
        val_loss, val_recall, val_ndcg, m = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state, _, _, _ = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device, semantic_net=semantic_net,
                )
                target = batch['target_video_id'].to(device)
                # 重排候选池
                candidates = _build_candidate_pool(target, num_items, n_rerank_neg)
                cand_emb = state_encoder.item_embedding(candidates)  # (B, 100, D)
                query = head.query(state).unsqueeze(1)  # (B, 1, D)
                cand_scores = (query * cand_emb).sum(dim=-1)  # (B, 100)
                # CE loss with target at position 0
                target_pos = torch.zeros(state.shape[0], dtype=torch.long, device=device)
                val_loss += F.cross_entropy(cand_scores, target_pos).item()
                r, n_ = _rerank_topk_metrics(cand_scores, k=10)
                val_recall += r; val_ndcg += n_; m += 1

        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss / max(m, 1),
            'val_recall@10': val_recall / max(m, 1),
            'val_ndcg@10': val_ndcg / max(m, 1),
        }
        logger.info(f"[Supervised] Epoch {epoch}: " + " | ".join(f"{k}={v:.4f}" for k, v in record.items() if k != 'epoch'))
        history.append(record)

        if early_stopping_patience > 0:
            if record['val_recall@10'] > best_recall + 1e-5:
                best_recall = record['val_recall@10']
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"  [Early Stop] best_epoch={best_epoch}, best_recall={best_recall:.4f}")
                    break

    return {'history': history, 'best_epoch': best_epoch, 'best_score': best_recall}


# ─────────────────────────────────────────────────────────────────
# 训练循环：BC 基线
# ─────────────────────────────────────────────────────────────────

def train_bc_only(
    state_encoder, reward_model, agent, train_loader, val_loader,
    device: str, epochs: int, batch_size: int, logger: logging.Logger,
    reward_scale: float = 1.0, early_stopping_patience: int = 5,
    semantic_net=None, action_mod_net=None,
) -> Dict:
    """BC 基线：仅训练 BC 模块 + 早停（基于 val_bc_loss 不再降低）。"""
    history = []
    best_val = float('inf')
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        state_encoder.eval()
        agent.train()
        epoch_metrics = {'bc_loss': []}

        for batch in train_loader:
            with torch.no_grad():
                state, next_state, reward, logged_act = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device, semantic_net=semantic_net,
                )
            agent.add_batch(state.detach(), logged_act.detach(),
                            (reward * reward_scale).detach(), next_state.detach())

            if len(agent.replay_buffer) >= batch_size:
                rl_batch = agent.sample_batch(batch_size)
                m = agent.update_bc(rl_batch)
                epoch_metrics['bc_loss'].append(m['bc_loss'])

        # eval BC loss on val
        agent.eval()
        val_bc_losses = []
        with torch.no_grad():
            for batch in val_loader:
                state, _, _, logged_act = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device, semantic_net=semantic_net,
                )
                bc_loss = agent.bc_module.calc_bc_loss(state, logged_act)
                val_bc_losses.append(bc_loss.item())

        record = {
            'epoch': epoch,
            'train_bc_loss': safe_mean(epoch_metrics['bc_loss']),
            'val_bc_loss': safe_mean(val_bc_losses),
        }
        logger.info(f"[BC-only] Epoch {epoch}: " + " | ".join(f"{k}={v:.4f}" for k, v in record.items() if k != 'epoch'))
        history.append(record)

        # 早停（NLL 越小越好）
        if early_stopping_patience > 0:
            if record['val_bc_loss'] < best_val - 1e-3:
                best_val = record['val_bc_loss']
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"  [Early Stop] best_epoch={best_epoch}, best_val_bc={best_val:.4f}")
                    break

    return {'history': history, 'best_epoch': best_epoch, 'best_score': -best_val}


# ─────────────────────────────────────────────────────────────────
# 训练循环：CQL-only / Full（混合训练）
# ─────────────────────────────────────────────────────────────────

def train_offline_rl(
    state_encoder, reward_model, agent, train_loader, val_loader,
    device: str, epochs: int, batch_size: int, bc_pretrain_steps: int,
    use_bc: bool, use_asa: bool, logger: logging.Logger,
    reward_scale: float = 1.0,
    reward_model_cf=None,
    bc_lambda_max: float = 0.3,
    bc_warmup_epochs: int = 3,
    early_stopping_patience: int = 8,
    early_stopping_metric: str = 'hr@10',
    num_items: int = None,
    semantic_net=None, action_mod_net=None,
    epoch_hook=None,
    multitask_heads=None,
    item_pop_logits: Optional[torch.Tensor] = None,
    mt_loss_weight: float = 1.0,
) -> Dict:
    """
    通用 Offline RL 训练循环（P2 版）。

    新特性：
    - reward_model_cf: 可选的反事实 reward 模型；提供时 Critic 训练用 r̂(s, a) 替代固定 reward
    - bc_warmup_epochs: BC λ 从 0.3*max 线性升至 max（防止 BC 与 PG 过早拉锯）
    - early_stopping: 基于 0.5*recall@10 + 0.5*action_cosine 的复合指标
    - use_bc=False 时关闭 BC（agent.bc_lambda=0）
    - use_asa=False 时关闭 ASA 更新
    """
    if not use_bc:
        agent.bc_lambda = 0.0

    use_cf_reward = reward_model_cf is not None

    # ── Encoder fine-tuning + Retrieval optimizer + MT optimizer ──
    encoder_opt = torch.optim.AdamW(state_encoder.parameters(), lr=3e-5, weight_decay=1e-5)
    if action_mod_net is not None:
        retrieval_opt = torch.optim.AdamW(action_mod_net.parameters(), lr=3e-4, weight_decay=1e-5)
    if multitask_heads is not None:
        mt_opt = torch.optim.AdamW(multitask_heads.parameters(), lr=3e-4, weight_decay=1e-5)

    # BC 预训练
    if bc_pretrain_steps > 0:
        logger.info(f"  [BC Pretrain] {bc_pretrain_steps} steps")
        step = 0
        for batch in train_loader:
            if step >= bc_pretrain_steps: break
            state, next_state, reward, logged_act = encode_states_and_rewards(
                batch, state_encoder, reward_model, device, semantic_net=semantic_net,
            )
            buffer_reward = (reward * reward_scale).detach()
            agent.add_batch(state.detach(), logged_act.detach(),
                            buffer_reward, next_state.detach())
            if len(agent.replay_buffer) >= batch_size:
                agent.update_bc(agent.sample_batch(batch_size))
                step += 1

    history = []
    best_score = -float('inf')
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        state_encoder.train()  # P4: fine-tune encoder
        agent.train()
        if semantic_net is not None: semantic_net.train()
        if action_mod_net is not None: action_mod_net.train()
        epoch_metrics: Dict[str, List[float]] = {}

        if use_bc:
            warmup_progress = min(epoch / max(bc_warmup_epochs, 1), 1.0)
            agent.bc_lambda = bc_lambda_max * (0.3 + 0.7 * warmup_progress)

        for batch in train_loader:
            with torch.no_grad():
                state_no_grad, next_state, reward, logged_act = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device, semantic_net=semantic_net,
                )
            buffer_reward = (reward * reward_scale).detach()
            agent.add_batch(state_no_grad.detach(), logged_act.detach(),
                            buffer_reward, next_state.detach())

            # ── Retrieval auxiliary loss + Multi-Task heads (every step) ──
            retrieval_loss = torch.tensor(0.0, device=device)
            mt_loss_total = torch.tensor(0.0, device=device)
            if (action_mod_net is not None or multitask_heads is not None) and num_items is not None:
                # Re-encode state WITH gradients
                state_grad, _, _, _ = encode_states_and_rewards(
                    batch, state_encoder, reward_model, device, semantic_net=semantic_net,
                )

                # Retrieval auxiliary loss with hard negatives (popularity^0.75)
                if action_mod_net is not None:
                    policy_act = agent.get_action(state_grad).detach()
                    query_mod = action_mod_net(policy_act)
                    state_proj = state_grad[:, :state_encoder.d_model]
                    query = state_proj + query_mod
                    # M7b: L2-normalize for cosine ranking
                    query_n = F.normalize(query, dim=-1)

                    target_id = batch['target_video_id'].to(device)
                    pos_emb = F.normalize(state_encoder.item_embedding(target_id), dim=-1)
                    # Hard negative: popularity-weighted (M7c)
                    if item_pop_logits is not None:
                        probs = torch.softmax(item_pop_logits.to(device), dim=0)
                        probs = probs.clone(); probs[0] = 0
                        probs = probs / probs.sum().clamp(min=1e-12)
                        neg_idx = torch.multinomial(probs, 256, replacement=True)
                    else:
                        neg_idx = torch.randint(1, num_items, (256,), device=device)
                    neg_emb = F.normalize(state_encoder.item_embedding(neg_idx), dim=-1)

                    # Temperature scale 让 cosine logits 散开（不然范围 [-1,1] softmax 太软）
                    tau_inv = 10.0
                    pos_logits = (query_n * pos_emb).sum(dim=-1, keepdim=True) * tau_inv
                    neg_logits = (query_n @ neg_emb.t()) * tau_inv
                    logits = torch.cat([pos_logits, neg_logits], dim=-1)
                    retrieval_loss = F.cross_entropy(
                        logits, torch.zeros(query_n.shape[0], dtype=torch.long, device=device),
                    )

                # Multi-Task BCE/MSE heads (M3)
                if multitask_heads is not None:
                    reward_dict = {k: v.to(device) for k, v in batch['reward_dict'].items()}
                    mt_out = multitask_heads.compute_loss(state_grad, reward_dict)
                    mt_loss_total = mt_out['mt_loss']

            if len(agent.replay_buffer) >= batch_size:
                rl_batch = agent.sample_batch(batch_size)
                metrics = {}
                metrics.update(agent.update_critic(rl_batch))
                metrics.update(agent.update_actor(rl_batch))
                # ASA 已禁用（M6 删除）
                agent._soft_update_target()

                # ── 联合反传 retrieval + multi-task + encoder ────
                aux_loss_terms = []
                if retrieval_loss.item() > 0:
                    aux_loss_terms.append(retrieval_loss)
                    metrics['retrieval_loss'] = retrieval_loss.item()
                if multitask_heads is not None:
                    aux_loss_terms.append(mt_loss_weight * mt_loss_total)
                    metrics['mt_loss'] = float(mt_loss_total.item())

                if aux_loss_terms:
                    encoder_opt.zero_grad()
                    if action_mod_net is not None:
                        retrieval_opt.zero_grad()
                    if multitask_heads is not None:
                        mt_opt.zero_grad()
                    combined = sum(aux_loss_terms)
                    combined.backward()
                    # M7g: 全局 grad clip
                    nn.utils.clip_grad_norm_(state_encoder.parameters(), 5.0)
                    if action_mod_net is not None:
                        nn.utils.clip_grad_norm_(action_mod_net.parameters(), 5.0)
                        retrieval_opt.step()
                    if multitask_heads is not None:
                        nn.utils.clip_grad_norm_(multitask_heads.parameters(), 5.0)
                        mt_opt.step()
                    encoder_opt.step()

                for k, v in metrics.items():
                    epoch_metrics.setdefault(k, []).append(v)

        # 评估
        eval_metrics = evaluate_agent(
            agent, state_encoder, reward_model, val_loader, device,
            reward_model_cf=reward_model_cf, reward_scale=reward_scale,
            num_items=num_items, semantic_net=semantic_net,
            action_mod_net=action_mod_net,
            item_pop_logits=item_pop_logits,
        )

        record = {'epoch': epoch}
        for k, vs in epoch_metrics.items():
            record[f'train_{k}'] = safe_mean(vs)
        for k, v in eval_metrics.items():
            record[f'val_{k}'] = v

        # 早停指标：直接用 val_hr@10_policy（更直接，避免 cosine 主导）
        primary_score = eval_metrics.get('hr@10_policy', 0.0)
        record['early_stop_score'] = primary_score

        variant_name = 'Full' if (use_bc and use_asa) else 'CQL-only'
        # 关键指标精简
        key_metrics = ['train_bellman', 'train_pg_loss', 'train_bc_loss',
                       'train_retrieval_loss', 'train_mt_loss',
                       'val_action_cosine',
                       'val_hr@5_policy', 'val_hr@10_policy', 'val_hr@20_policy',
                       'val_ndcg@10_policy', 'val_mrr_policy', 'val_gauc_policy',
                       'early_stop_score']
        msg_parts = [f"{k}={record[k]:.4f}" for k in key_metrics if k in record]
        logger.info(f"[{variant_name}] Epoch {epoch}: " + " | ".join(msg_parts))
        history.append(record)

        # epoch hook：用于外层保存 latest/best checkpoint
        if epoch_hook is not None:
            try:
                epoch_hook(epoch, eval_metrics, history)
            except Exception as e:
                logger.warning(f'epoch_hook failed: {e}')

        # 早停判定（基于 hr@10_policy）
        if early_stopping_metric != 'none' and early_stopping_patience > 0:
            score = primary_score
            if score > best_score + 1e-4:
                best_score = score
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"  [Early Stop] 触发：best_epoch={best_epoch}, "
                                f"best_hr@10={best_score:.4f}, patience={patience_counter}")
                    break

    return {'history': history, 'best_epoch': best_epoch, 'best_score': best_score}


def _gauc_per_batch(scores: torch.Tensor) -> torch.Tensor:
    """
    GAUC per batch: 每个样本 (1 pos at index 0 + N negs) 的局部 AUC，
    然后跨样本平均。单 GT 设定下：

        AUC_i = P(score_pos > score_neg) = (1/N) * Σ_j [score_pos > score_neg_j]
              = 1 - rank_normalized

    其中 rank ∈ [0, N]，0 表示 pos 排第一。

    Returns: (B,) 张量
    """
    B, K = scores.shape
    pos_score = scores[:, 0:1]                                       # (B, 1)
    neg_scores = scores[:, 1:]                                       # (B, K-1)
    wins = (pos_score > neg_scores).float().sum(dim=-1)              # (B,)
    ties = (pos_score == neg_scores).float().sum(dim=-1)
    auc = (wins + 0.5 * ties) / max(K - 1, 1)
    return auc


def evaluate_agent(
    agent, state_encoder, reward_model, val_loader, device,
    reward_model_cf=None, reward_scale: float = 1.0,
    num_items: int = None, n_rerank_neg: int = 99,
    semantic_net=None, action_mod_net=None,
    item_pop_logits: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    在验证集/测试集上评估排序质量。

    精简后只保留有意义的指标：
      - hr@{5,10,20}_policy / _logged / _random
      - ndcg@{5,10,20}_policy / _logged / _random
      - mrr_policy / _logged / _random
      - gauc_policy / _logged / _random
      - reward_components: engagement / utility / debiased_gain / cognitive_cost
      - bc_loss / action_cosine（监控用）

    被删的噪声指标：avg_q, drift_ranking, drift_control, action_drift,
                  policy_value_proxy(假 SNIPS), cf_reward_*, recall@10 兼容字段
    """
    agent.eval()
    state_encoder.eval()
    n = 0
    drift_cosine = []
    bc_losses = []
    reward_components = {'engagement': [], 'utility': [], 'debiased_gain': [], 'cognitive_cost': []}

    rank_ks = (5, 10, 20)
    metric_keys = [f'hr@{k}' for k in rank_ks] + [f'ndcg@{k}' for k in rank_ks] + ['mrr', 'gauc']
    rank_buf_policy: Dict[str, List[float]] = {k: [] for k in metric_keys}
    rank_buf_logged: Dict[str, List[float]] = {k: [] for k in metric_keys}
    rank_buf_random: Dict[str, List[float]] = {k: [] for k in metric_keys}

    n_ranking = agent.n_ranking_dims

    with torch.no_grad():
        for batch in val_loader:
            state, _, reward, logged_act = encode_states_and_rewards(
                batch, state_encoder, reward_model, device, semantic_net=semantic_net,
            )
            policy_act = agent.get_action(state)

            cos_per_sample = F.cosine_similarity(policy_act, logged_act, dim=-1)
            drift_cosine.append(cos_per_sample.mean().item())
            bc_losses.append(agent.bc_module.calc_bc_loss(state, logged_act).item())

            # ── Top-K 重排（100 候选池）─────────────────────
            if num_items is not None:
                target_id = batch['target_video_id'].to(device)
                B = state.shape[0]
                candidates = _build_candidate_pool(
                    target_id, num_items, n_rerank_neg,
                    item_pop_logits=item_pop_logits,
                )
                cand_emb = state_encoder.item_embedding(candidates)  # (B, 100, D)
                # M7b: L2-norm 用 cosine 排序，避免热门 emb 范数大占便宜
                cand_emb_n = F.normalize(cand_emb, dim=-1)

                state_proj = state[:, :state_encoder.d_model]
                state_proj_n = F.normalize(state_proj, dim=-1).unsqueeze(1)  # (B, 1, D)

                if action_mod_net is not None:
                    # policy
                    policy_query = state_proj + action_mod_net(policy_act)
                    policy_query_n = F.normalize(policy_query, dim=-1).unsqueeze(1)
                    policy_scores = (policy_query_n * cand_emb_n).sum(dim=-1)

                    # logged
                    logged_query = state_proj + action_mod_net(logged_act)
                    logged_query_n = F.normalize(logged_query, dim=-1).unsqueeze(1)
                    logged_scores = (logged_query_n * cand_emb_n).sum(dim=-1)

                    # random action（同维度）作为 sanity check
                    rand_act = torch.empty_like(policy_act).uniform_(-1, 1)
                    if n_ranking < policy_act.shape[-1]:
                        rand_act[:, n_ranking:] = (rand_act[:, n_ranking:] + 1) / 2
                    rand_query = state_proj + action_mod_net(rand_act)
                    rand_query_n = F.normalize(rand_query, dim=-1).unsqueeze(1)
                    rand_scores = (rand_query_n * cand_emb_n).sum(dim=-1)
                else:
                    policy_scores = (state_proj_n * cand_emb_n).sum(dim=-1)
                    logged_scores = policy_scores
                    rand_scores = policy_scores

                target_pos = torch.zeros(B, dtype=torch.long, device=device)
                m_p = _ranking_metrics(policy_scores, target_pos, ks=rank_ks)
                m_l = _ranking_metrics(logged_scores, target_pos, ks=rank_ks)
                m_r = _ranking_metrics(rand_scores, target_pos, ks=rank_ks)
                # GAUC
                m_p['gauc'] = _gauc_per_batch(policy_scores).mean().item()
                m_l['gauc'] = _gauc_per_batch(logged_scores).mean().item()
                m_r['gauc'] = _gauc_per_batch(rand_scores).mean().item()
                for k in metric_keys:
                    rank_buf_policy[k].append(m_p[k])
                    rank_buf_logged[k].append(m_l[k])
                    rank_buf_random[k].append(m_r[k])

            # reward 分量监控（与 encode 中的 reward 计算保持一致：random_feedback=None）
            from cognitive_rec.src.training.encode import estimate_feedback
            reward_dict = {k: v.to(device) for k, v in batch['reward_dict'].items()}
            semantic_feats = batch['target_semantic_feats'].to(device)
            cognitive_capacity = batch['cognitive_capacity'].to(device).squeeze(-1)
            standard_feedback = estimate_feedback(reward_dict)
            _, breakdown = reward_model(
                reward_dict=reward_dict,
                semantic_feats=semantic_feats,
                cognitive_budget=cognitive_capacity,
                standard_feedback=standard_feedback,
                random_feedback=None,
            )
            for k in reward_components:
                reward_components[k].append(breakdown[k].mean().item())
            n += 1

    result = {
        'action_cosine': safe_mean(drift_cosine),
        'bc_loss': safe_mean(bc_losses),
        'r_engagement': safe_mean(reward_components['engagement']),
        'r_utility': safe_mean(reward_components['utility']),
        'r_debiased_gain': safe_mean(reward_components['debiased_gain']),
        'r_cognitive_cost': safe_mean(reward_components['cognitive_cost']),
    }
    # 多档指标（policy / logged / random 三组）
    for k in metric_keys:
        result[f'{k}_policy'] = safe_mean(rank_buf_policy[k])
        result[f'{k}_logged'] = safe_mean(rank_buf_logged[k])
        result[f'{k}_random'] = safe_mean(rank_buf_random[k])
    return result


# ─────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────

def run_one_variant(
    variant: str, seed: int, num_items: int, train_loader, val_loader,
    enc_cfg, user_cfg, rew_cfg, rl_cfg, device,
    epochs: int, batch_size: int, bc_pretrain: int,
    out_dir: Path, reward_model_cf=None, test_loader=None,
) -> Dict:
    """单 variant + 单 seed 的训练入口。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    log_path = out_dir / f'train_seed{seed}.log'
    logger = setup_logger(f'exp_{variant}_seed{seed}', log_path)

    logger.info("=" * 70)
    logger.info(f"开始训练: {variant} (seed={seed})")
    logger.info("=" * 70)

    t0 = time.time()
    state_encoder, reward_model, agent, semantic_net, action_mod_net, multitask_heads = build_models(
        num_items, enc_cfg, user_cfg, rew_cfg, rl_cfg, device,
    )

    if variant == 'supervised':
        result = train_supervised(
            state_encoder, reward_model, train_loader, val_loader,
            num_items, device, epochs, logger, semantic_net=None, action_mod_net=None,
        )
    elif variant == 'bc_only':
        result = train_bc_only(
            state_encoder, reward_model, agent, train_loader, val_loader,
            device, epochs, batch_size, logger,
            reward_scale=rl_cfg.reward_scale, semantic_net=semantic_net, action_mod_net=action_mod_net,
        )
    elif variant == 'cql_only':
        result = train_offline_rl(
            state_encoder, reward_model, agent, train_loader, val_loader,
            device, epochs, batch_size, bc_pretrain,
            use_bc=False, use_asa=False, logger=logger,
            reward_scale=rl_cfg.reward_scale,
            reward_model_cf=reward_model_cf,
            bc_lambda_max=rl_cfg.bc_lambda,
            bc_warmup_epochs=5, num_items=num_items,
            semantic_net=semantic_net, action_mod_net=action_mod_net,
        )
    elif variant == 'full':
        result = train_offline_rl(
            state_encoder, reward_model, agent, train_loader, val_loader,
            device, epochs, batch_size, bc_pretrain,
            use_bc=True, use_asa=True, logger=logger,
            reward_scale=rl_cfg.reward_scale,
            reward_model_cf=reward_model_cf,
            bc_lambda_max=rl_cfg.bc_lambda,
            bc_warmup_epochs=5, num_items=num_items,
            semantic_net=semantic_net, action_mod_net=action_mod_net,
        )

    elapsed = time.time() - t0
    result['elapsed_sec'] = elapsed
    result['variant'] = variant
    result['seed'] = seed

    # 测试集最终评估（只对有 RL agent 的 variant 做完整评估）
    if test_loader is not None and variant in ('cql_only', 'full'):
        logger.info(f"  [Test Eval] 在测试集上评估...")
        test_metrics = evaluate_agent(
            agent, state_encoder, reward_model, test_loader, device,
            reward_model_cf=reward_model_cf, reward_scale=rl_cfg.reward_scale,
            num_items=num_items, semantic_net=semantic_net,
            action_mod_net=action_mod_net,
        )
        result['test_metrics'] = test_metrics
        logger.info(f"  [Test] recall@10={test_metrics['recall@10']:.4f} "
                    f"ndcg@10={test_metrics['ndcg@10']:.4f} "
                    f"cosine={test_metrics['action_cosine']:.4f} "
                    f"cf_gain={test_metrics.get('cf_reward_gain', 0):.4f}")
    elif test_loader is not None and variant == 'supervised':
        # Supervised 测试集评估（重排）
        logger.info(f"  [Test Eval] 监督学习测试集...")
        state_encoder.eval()
        # head 已在 train_supervised 内部局部，需要保存返回。简化：跳过 supervised test eval
        # 在 P3 可以重构 train_supervised 把 head 返回
        result['test_metrics'] = {'note': 'supervised test eval skipped (head not exposed)'}

    history_path = out_dir / f'history_seed{seed}.json'
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, default=str)

    logger.info(f"完成 {variant} (seed={seed})，用时 {elapsed:.1f}s")
    return result


def aggregate_seeds(seed_results: List[Dict]) -> Dict:
    """对多 seed 结果做均值±方差汇总。"""
    if not seed_results:
        return {}

    # 取每 seed 最佳 epoch 的指标（而非最后 epoch）
    best_records = []
    for r in seed_results:
        history = r.get('history', [])
        if not history:
            continue
        best_epoch = r.get('best_epoch', 0)
        if best_epoch > 0 and best_epoch <= len(history):
            best_records.append(history[best_epoch - 1])
        else:
            best_records.append(history[-1])

    if not best_records:
        return {}

    # 收集所有数值键
    keys = set()
    for r in best_records:
        for k, v in r.items():
            if isinstance(v, (int, float)) and k != 'epoch':
                keys.add(k)

    agg = {}
    for k in keys:
        vals = [r.get(k) for r in best_records if isinstance(r.get(k), (int, float))]
        vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
        if vals:
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            # 95% CI: mean ± 1.96 * std / sqrt(n)（正态近似）
            ci95 = 1.96 * std / math.sqrt(len(vals)) if len(vals) > 0 else 0.0
            agg[k] = {
                'mean': mean,
                'std': std,
                'ci95': ci95,
                'values': vals,
                'n': len(vals),
            }
    return agg


def paired_ttest_compare(
    results_a: List[Dict], results_b: List[Dict], metric_key: str,
) -> Dict:
    """
    配对 t 检验：对两组 seed 结果在指定 metric 上做配对比较。
    要求两组 seed 数量相同且 seed 顺序一致。
    """
    vals_a, vals_b = [], []
    for ra, rb in zip(results_a, results_b):
        ha = ra.get('history', [])
        hb = rb.get('history', [])
        if not ha or not hb:
            continue
        epoch_a = ra.get('best_epoch', 0) or len(ha)
        epoch_b = rb.get('best_epoch', 0) or len(hb)
        a = ha[min(epoch_a - 1, len(ha) - 1)].get(metric_key)
        b = hb[min(epoch_b - 1, len(hb) - 1)].get(metric_key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not (math.isnan(a) or math.isnan(b)):
                vals_a.append(a); vals_b.append(b)

    if len(vals_a) < 2:
        return {'n': len(vals_a), 'note': 'need >=2 paired samples'}

    diffs = np.array(vals_a) - np.array(vals_b)
    mean_diff = float(diffs.mean())
    std_diff = float(diffs.std(ddof=1))
    n = len(diffs)
    if std_diff < 1e-12:
        return {'n': n, 'mean_diff': mean_diff, 'p_value': None,
                'note': 'zero variance'}
    t_stat = mean_diff / (std_diff / math.sqrt(n))
    # 双侧 p：t 分布近似（n-1 自由度），无 scipy 时用正态近似
    try:
        from scipy import stats as _scipy_stats
        p_value = float(2.0 * (1.0 - _scipy_stats.t.cdf(abs(t_stat), df=n - 1)))
    except Exception:
        # 正态近似（n>=10 时合理）
        from math import erf
        p_value = float(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t_stat) / math.sqrt(2.0)))))
    return {
        'n': n,
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        't_stat': float(t_stat),
        'p_value': p_value,
        'significant_at_0.05': bool(p_value < 0.05),
    }


def main():
    # ── P2 配置 ─────────────────────────────────────────────
    EPOCHS = 10
    BC_PRETRAIN = 1000
    BATCH_SIZE = 256
    SEEDS = [42]
    USE_COUNTERFACTUAL_REWARD = False
    REWARD_CF_PRETRAIN_EPOCHS = 2

    data_cfg, enc_cfg, user_cfg, video_cfg, rew_cfg, rl_cfg, train_cfg = get_default_configs()
    train_cfg.batch_size = BATCH_SIZE
    train_cfg.epochs = EPOCHS
    device = train_cfg.device

    print("=" * 70)
    print("[P2 Setup] 加载数据 + 预训练反事实 reward 模型")
    print("=" * 70)
    print(f"  设备: {device}")
    print(f"  epochs={EPOCHS}, seeds={SEEDS}, batch_size={BATCH_SIZE}")
    print(f"  use_cf_reward={USE_COUNTERFACTUAL_REWARD}")

    dataset, train_loader, val_loader, test_loader, _, _, _ = build_datasets_and_loaders(
        data_cfg, video_cfg, train_cfg,
    )
    num_items = dataset.vocab_size
    print(f"  词表大小: {num_items}, 训练集: {len(train_loader.dataset)}, 验证集: {len(val_loader.dataset)}")

    # ── 反事实 reward 模型预训练（共享给所有 RL variant） ──
    reward_model_cf = None
    if USE_COUNTERFACTUAL_REWARD:
        from cognitive_rec.src.rl.reward_predictor import (
            CounterfactualRewardModel, pretrain_reward_model,
        )

        cf_log_path = RESULTS_DIR / 'reward_cf.log'
        cf_logger = setup_logger('reward_cf', cf_log_path)
        cf_logger.info("=" * 70)
        cf_logger.info("反事实 Reward 模型预训练")
        cf_logger.info("=" * 70)

        # 用一个临时 state_encoder 编码 state 与 logged reward
        torch.manual_seed(42)
        tmp_se, tmp_rm, _, _, _, _ = build_models(
            num_items, enc_cfg, user_cfg, rew_cfg, rl_cfg, device,
        )
        # 冻结 encoder
        for p in tmp_se.parameters():
            p.requires_grad = False

        reward_model_cf = CounterfactualRewardModel(
            state_dim=tmp_se.state_dim, action_dim=rl_cfg.action_dim,
            hidden_dim=128,
        ).to(device)

        cf_history = pretrain_reward_model(
            reward_model_cf, train_loader, tmp_se, tmp_rm, device,
            n_epochs=REWARD_CF_PRETRAIN_EPOCHS,
            reward_scale=rl_cfg.reward_scale,
            logger=cf_logger,
        )
        with open(RESULTS_DIR / 'reward_cf_history.json', 'w', encoding='utf-8') as f:
            json.dump(cf_history, f, indent=2)
        cf_logger.info("反事实 reward 模型已冻结")

    # ── 主对照实验：4 variant × N seed ─────────────────────
    summary = {}
    variants = ['supervised', 'bc_only', 'cql_only', 'full']
    all_seed_results: Dict[str, List[Dict]] = {}

    for variant in variants:
        out_dir = RESULTS_DIR / variant
        out_dir.mkdir(parents=True, exist_ok=True)

        seed_results = []
        for seed in SEEDS:
            result = run_one_variant(
                variant, seed, num_items, train_loader, val_loader,
                enc_cfg, user_cfg, rew_cfg, rl_cfg, device,
                EPOCHS, BATCH_SIZE, BC_PRETRAIN, out_dir,
                reward_model_cf=reward_model_cf if variant in ('cql_only', 'full') else None,
                test_loader=test_loader,
            )
            seed_results.append(result)

        all_seed_results[variant] = seed_results
        agg = aggregate_seeds(seed_results)
        with open(out_dir / 'aggregate.json', 'w', encoding='utf-8') as f:
            json.dump(agg, f, indent=2)

        summary[variant] = {
            'n_seeds': len(SEEDS),
            'seeds': SEEDS,
            'elapsed_sec_total': sum(r.get('elapsed_sec', 0) for r in seed_results),
            'aggregate': agg,
        }

    # ── 配对 t 检验（统计显著性）─────────────────────
    print("=" * 70)
    print("[配对 t 检验] Full vs CQL-only")
    print("=" * 70)
    significance_tests = {}
    if 'full' in all_seed_results and 'cql_only' in all_seed_results:
        for metric in ['val_recall@10', 'val_ndcg@10', 'val_action_cosine',
                       'val_cf_reward_gain', 'val_drift_ranking']:
            t = paired_ttest_compare(
                all_seed_results['full'], all_seed_results['cql_only'], metric,
            )
            significance_tests[f'full_vs_cql_only/{metric}'] = t
            if t.get('p_value') is not None:
                print(f"  Full vs CQL-only / {metric}: "
                      f"diff={t.get('mean_diff', 0):.4f}, p={t['p_value']:.4f} "
                      f"({'sig' if t.get('significant_at_0.05') else 'n.s.'})")

    with open(RESULTS_DIR / 'significance.json', 'w', encoding='utf-8') as f:
        json.dump(significance_tests, f, indent=2)

    summary['significance_tests'] = significance_tests
    with open(RESULTS_DIR / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=str)

    print("=" * 70)
    print(f"全部完成。结果保存在 {RESULTS_DIR}")
    print("=" * 70)

    # ── 自动生成分析图表和学术表格 ─────────────────────
    print("\n" + "=" * 70)
    print("[Post-Analysis] 生成训练曲线 + 消融对比图表...")
    print("=" * 70)
    from cognitive_rec.experiments.analysis_plots import main as run_analysis
    run_analysis()

    # ── 自动生成实验报告 ─────────────────────────────
    print("\n" + "=" * 70)
    print("[Report] 生成实验报告...")
    print("=" * 70)
    from cognitive_rec.experiments.build_report import main as run_report
    run_report()
    print("\n全部完成！")


if __name__ == '__main__':
    main()
