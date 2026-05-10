"""
train.py
========
主训练脚本：串联 Dataset → State Encoder → RewardModel → OfflineRLAgent。

完整的 Offline RL 训练 Loop：
  1. 加载数据，构建 Dataset
  2. 初始化 State Encoder (Transformer)、RewardModel、RL Agent
  3. 预热：BC 预训练
  4. 主循环：遍历 DataLoader → 编码 State → 计算 Reward → 填充 Buffer → RL 训练
  5. 定期评估、保存 checkpoint

用法:
  python cognitive_rec/train.py
  python cognitive_rec/train.py --sample_users 100 --epochs 20
"""

import os
import sys
import time
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# 将项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cognitive_rec.src.config import (
    DataConfig, EncoderConfig, UserEncoderConfig, VideoFeatureConfig, RewardConfig, RLConfig, TrainConfig,
    get_default_configs, SAVE_DIR, LOG_DIR, DEVICE,
)
from cognitive_rec.src.data.data_utils import build_datasets_and_loaders
from cognitive_rec.src.training import (
    encode_states_and_rewards, bc_pretrain, evaluate, save_checkpoint,
)
from cognitive_rec.src.models.state_encoder import TransformerStateEncoder
from cognitive_rec.src.models.reward_func import RewardModel
from cognitive_rec.src.rl.rl_agent import OfflineRLAgent


def setup_logging(log_dir: str) -> logging.Logger:
    """配置日志记录。"""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('CognitiveRec')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(
        Path(log_dir) / f'train_{datetime.now():%Y%m%d_%H%M%S}.log'
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def train(
    data_cfg: DataConfig,
    enc_cfg: EncoderConfig,
    user_cfg: UserEncoderConfig,
    video_cfg: VideoFeatureConfig,
    rew_cfg: RewardConfig,
    rl_cfg: RLConfig,
    train_cfg: TrainConfig,
):
    """主训练函数。"""
    logger = setup_logging(train_cfg.log_dir)
    device = train_cfg.device
    logger.info(f"Device: {device}")

    # ── 1. 数据 ──────────────────────────────────────────────────
    dataset, train_loader, val_loader, _, _, _, _ = build_datasets_and_loaders(
        data_cfg, video_cfg, train_cfg,
    )
    logger.info(f"训练集: {len(train_loader.dataset)} 样本, "
                f"验证集: {len(val_loader.dataset)} 样本")

    # ── 2. 模型 ──────────────────────────────────────────────────
    num_items = dataset.vocab_size
    state_dim = enc_cfg.state_dim  # d_model + 1 (+ user_emb_dim if enabled)

    state_encoder = TransformerStateEncoder(
        num_items=num_items,
        d_model=enc_cfg.d_model,
        n_heads=enc_cfg.n_heads,
        n_layers=enc_cfg.n_layers,
        d_ff=enc_cfg.d_ff,
        dropout=enc_cfg.dropout,
        max_seq_len=enc_cfg.max_seq_len,
        video_feat_dim=enc_cfg.video_feat_dim,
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
        device=device,
    ).to(device)

    total_params = sum(p.numel() for p in state_encoder.parameters()) \
                 + sum(p.numel() for p in reward_model.parameters()) \
                 + sum(p.numel() for p in agent.parameters())
    logger.info(f"模型参数总量: {total_params:,}")
    logger.info(f"  StateEncoder: {sum(p.numel() for p in state_encoder.parameters()):,}")
    logger.info(f"  RewardModel:  {sum(p.numel() for p in reward_model.parameters()):,}")
    logger.info(f"  RL Agent:     {sum(p.numel() for p in agent.parameters()):,}")
    logger.info(f"  动作空间: {rl_cfg.action_dim}D (ranking: {rl_cfg.n_ranking_dims}, control: {rl_cfg.n_control_dims})")

    # ── 3. BC 预训练 ─────────────────────────────────────────────
    if train_cfg.bc_pretrain_steps > 0:
        bc_pretrain(agent, train_loader, state_encoder, reward_model,
                     train_cfg.bc_pretrain_steps, device, logger)

    # ── 4. 主训练循环 ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("开始 Offline RL 训练")
    logger.info("=" * 60)

    history = []
    best_val_metric = float('-inf')
    patience_counter = 0

    for epoch in range(1, train_cfg.epochs + 1):
        epoch_start = time.time()
        epoch_metrics = {}

        for step, batch in enumerate(train_loader):
            # 编码 state + reward + logged_action
            state, next_state, reward, logged_act = encode_states_and_rewards(
                batch, state_encoder, reward_model, device,
            )

            # 构造 done flag（简化：最后一个 batch 中部分样本可能序列结束）
            done = torch.zeros(state.shape[0], 1, device=device)

            # 批量填充 replay buffer（比逐条 add 快 10-50x）
            agent.add_batch(state.detach(), logged_act.detach(),
                           reward.detach(), next_state.detach())

            # RL 训练步
            if len(agent.replay_buffer) >= train_cfg.batch_size:
                rl_metrics = agent.train_step(train_cfg.batch_size)

                for k, v in rl_metrics.items():
                    epoch_metrics[k] = epoch_metrics.get(k, 0) + v

                if (step + 1) % train_cfg.log_interval == 0:
                    avg_m = {k: v / (step + 1) for k, v in epoch_metrics.items()}
                    logger.info(
                        f"  Epoch {epoch} Step {step+1}: "
                        + " | ".join(f"{k}={v:.4f}" for k, v in avg_m.items())
                    )

        # Epoch 统计
        n_steps = len(train_loader)
        avg_metrics = {k: v / max(n_steps, 1) for k, v in epoch_metrics.items()}
        elapsed = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch}/{train_cfg.epochs} ({elapsed:.1f}s): "
            + " | ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items())
        )

        # 评估
        eval_metrics = None
        if epoch % train_cfg.eval_interval == 0:
            eval_metrics = evaluate(agent, val_loader, state_encoder,
                                     reward_model, device, logger)
            avg_metrics.update(eval_metrics)

            # Early Stopping 检查（基于 avg_q）
            current_val_metric = eval_metrics.get('avg_q', float('-inf'))
            if current_val_metric > best_val_metric:
                best_val_metric = current_val_metric
                patience_counter = 0
                # 保存最佳模型
                save_checkpoint(agent, state_encoder, reward_model,
                              'best', train_cfg.save_dir, logger)
                logger.info(f"  [Early Stopping] 新最佳模型，avg_q={best_val_metric:.4f}")
            else:
                patience_counter += 1
                logger.info(f"  [Early Stopping] 耐心值 {patience_counter}/{train_cfg.early_stopping_patience}")

                if train_cfg.early_stopping_patience > 0 and patience_counter >= train_cfg.early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break

        # 保存 checkpoint
        if epoch % train_cfg.save_interval == 0:
            save_checkpoint(agent, state_encoder, reward_model,
                          epoch, train_cfg.save_dir, logger)

        history.append(avg_metrics)

    # ── 5. 最终保存 ──────────────────────────────────────────────
    save_checkpoint(agent, state_encoder, reward_model,
                    train_cfg.epochs, train_cfg.save_dir, logger)

    # 保存训练历史
    history_path = Path(train_cfg.log_dir) / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"训练历史已保存: {history_path}")

    logger.info("训练完成！")
    return agent, state_encoder, reward_model


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description='认知稳态推荐系统训练')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--sample_users', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--seq_len', type=int, default=50)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--early_stopping_patience', type=int, default=0,
                        help='Early stopping 耐心值，0=禁用')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    data_cfg, enc_cfg, user_cfg, video_cfg, rew_cfg, rl_cfg, train_cfg = get_default_configs()

    if args.data_dir:
        data_cfg.data_dir = args.data_dir
    if args.sample_users:
        data_cfg.sample_users = args.sample_users
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.epochs:
        train_cfg.epochs = args.epochs
    if args.lr:
        rl_cfg.lr_actor = rl_cfg.lr_critic = args.lr
    if args.d_model:
        enc_cfg.d_model = args.d_model
    if args.seq_len:
        data_cfg.seq_len = enc_cfg.max_seq_len = args.seq_len
    if args.device:
        train_cfg.device = args.device
    if args.early_stopping_patience is not None:
        train_cfg.early_stopping_patience = args.early_stopping_patience

    train(data_cfg, enc_cfg, user_cfg, video_cfg, rew_cfg, rl_cfg, train_cfg)
