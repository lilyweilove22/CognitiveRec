"""
train_full.py — Full model (CRR + 弱BC + PG + 多任务监督)
A100 远程训练入口（v3）。

v3 变更：
- action_dim 16，logged_action 重设计无泄漏
- BC 弱化 + PG 主导，删 ASA
- 加 multi-task BCE/MSE heads (is_click/is_like/long_view/play_progress)
- L2-norm cosine ranking + popularity hard negative
- 早停切到 hr@10_policy
- item_pop_logits 全局共享
"""
import sys, os, json, time, argparse
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np

# ── A100 优化 ─────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True

# 启用 AMP bf16
import cognitive_rec.src.training.encode as encode_mod
encode_mod.USE_AMP_BF16 = True

from cognitive_rec.src.config import get_default_configs
from cognitive_rec.src.data.data_utils import build_datasets_and_loaders
from cognitive_rec.experiments.run_ablations import (
    build_models, train_offline_rl, evaluate_agent, setup_logger, RESULTS_DIR,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=None,
                   help='覆盖配置中的 batch_size，A100 80G 推荐 1024-4096')
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--sample_users', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true', help='从 latest.pt 续训')
    p.add_argument('--bc_pretrain', type=int, default=500,
                   help='BC 预训练步数（v3 弱 BC 下降低）')
    return p.parse_args()


def save_checkpoint(path, se, rm, agent, sn, amn, mt,
                    epoch, history, best_score, best_epoch):
    """保存完整训练状态（含 optimizer，用于精确续训）。"""
    ckpt = {
        'epoch': epoch,
        'history': history,
        'best_score': best_score,
        'best_epoch': best_epoch,
        'state_encoder': se.state_dict(),
        'reward_model': rm.state_dict(),
        'critic': agent.critic.state_dict(),
        'critic_target': agent.critic_target.state_dict(),
        'v_net': agent.v_net.state_dict(),
        'v_target': agent.v_target.state_dict(),
        'bc_module': agent.bc_module.state_dict(),
        'critic_opt': agent.critic_opt.state_dict(),
        'v_opt': agent.v_opt.state_dict(),
        'actor_opt': agent.actor_opt.state_dict(),
    }
    if sn is not None:  ckpt['semantic_net'] = sn.state_dict()
    if amn is not None: ckpt['action_mod_net'] = amn.state_dict()
    if mt is not None:  ckpt['multitask_heads'] = mt.state_dict()
    tmp = str(path) + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, se, rm, agent, sn, amn, mt, logger):
    """加载完整训练状态。返回 (start_epoch, history, best_score, best_epoch)。"""
    ckpt = torch.load(path, map_location='cuda', weights_only=False)
    se.load_state_dict(ckpt['state_encoder'])
    rm.load_state_dict(ckpt['reward_model'])
    agent.critic.load_state_dict(ckpt['critic'])
    agent.critic_target.load_state_dict(ckpt['critic_target'])
    agent.v_net.load_state_dict(ckpt['v_net'])
    agent.v_target.load_state_dict(ckpt['v_target'])
    agent.bc_module.load_state_dict(ckpt['bc_module'])
    agent.critic_opt.load_state_dict(ckpt['critic_opt'])
    agent.v_opt.load_state_dict(ckpt['v_opt'])
    agent.actor_opt.load_state_dict(ckpt['actor_opt'])
    if sn is not None and 'semantic_net' in ckpt: sn.load_state_dict(ckpt['semantic_net'])
    if amn is not None and 'action_mod_net' in ckpt: amn.load_state_dict(ckpt['action_mod_net'])
    if mt is not None and 'multitask_heads' in ckpt: mt.load_state_dict(ckpt['multitask_heads'])
    logger.info(f"[Resume] Loaded checkpoint from epoch {ckpt['epoch']}, "
                f"best_score={ckpt.get('best_score', 0):.4f}@epoch{ckpt.get('best_epoch', 0)}")
    return (ckpt['epoch'], ckpt.get('history', []),
            ckpt.get('best_score', float('-inf')), ckpt.get('best_epoch', 0))


def compute_item_pop_logits(train_ds, num_items: int, device: str,
                             alpha: float = 0.75) -> torch.Tensor:
    """
    遍历训练集统计 item 出现频次，返回 log(freq^α) ∈ R^num_items。
    用于 popularity-based negative sampling 与 hard negative。
    """
    counts = np.zeros(num_items, dtype=np.float64)
    # 遍历 prebuilt arrays
    for uid, vids in train_ds._ug_vids.items():
        for v in vids:
            mapped = train_ds.video_id_to_idx.get(int(v), 0)
            if 0 < mapped < num_items:
                counts[mapped] += 1
    counts = np.maximum(counts, 1.0) ** alpha
    # 取 log 作为 logits 给 softmax
    logits = np.log(counts)
    # padding=0 极小
    logits[0] = -1e9
    return torch.from_numpy(logits.astype(np.float32))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dc, ec, uc, vc, rc, rlc, tc = get_default_configs()
    tc.epochs = args.epochs
    if args.batch_size: tc.batch_size = args.batch_size
    if args.num_workers is not None: tc.num_workers = args.num_workers
    if args.sample_users: dc.sample_users = args.sample_users

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        print('WARNING: CUDA not available, falling back to CPU')

    out = RESULTS_DIR / 'full'
    out.mkdir(parents=True, exist_ok=True)
    logger = setup_logger('full_train', out / 'train.log')

    if device == 'cuda':
        dev_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f'Device: {dev_name} | total_mem={total_mem:.1f}GB')
    logger.info(f'batch={tc.batch_size} seq={dc.seq_len} epochs={tc.epochs} '
                f'workers={tc.num_workers} amp_bf16={encode_mod.USE_AMP_BF16}')

    # ── 数据 ─────────────────────────────────────
    t_data = time.time()
    ds, tl, vl, tstl, train_ds, _, _ = build_datasets_and_loaders(dc, vc, tc)
    num = ds.vocab_size
    logger.info(f'Vocab: {num:,} | Train: {len(tl.dataset):,} | Val: {len(vl.dataset):,} '
                f'| Test: {len(tstl.dataset):,} | data_load_time={time.time()-t_data:.0f}s')

    # 计算 item popularity logits（用于 hard negative）
    t_pop = time.time()
    item_pop_logits = compute_item_pop_logits(train_ds, num, device)
    logger.info(f'item_pop_logits computed in {time.time()-t_pop:.0f}s '
                f'| range=[{item_pop_logits[1:].min():.2f}, {item_pop_logits.max():.2f}]')

    # ── 模型 ─────────────────────────────────────
    se, rm, agent, sn, amn, mt = build_models(num, ec, uc, rc, rlc, device)

    n_params = (sum(p.numel() for p in se.parameters()) +
                sum(p.numel() for p in rm.parameters()) +
                sum(p.numel() for p in agent.parameters()) +
                sum(p.numel() for p in mt.parameters()))
    logger.info(f'Total params: {n_params:,} | state_dim={se.state_dim} action_dim={rlc.action_dim}')
    logger.info(f'crr_beta={rlc.crr_beta} bc_lambda={rlc.bc_lambda} pg_weight={rlc.pg_weight} '
                f'gamma={rlc.gamma} tau={rlc.tau} lr_actor={rlc.lr_actor} lr_critic={rlc.lr_critic}')

    # ── 续训 ─────────────────────────────────────
    latest_path = out / 'latest.pt'
    if args.resume and latest_path.exists():
        try:
            start_epoch, _hist, _, _ = load_checkpoint(
                latest_path, se, rm, agent, sn, amn, mt, logger,
            )
            tc.epochs = max(args.epochs, start_epoch + 1)
            logger.info(f'[Resume] Continuing from epoch {start_epoch+1} → {tc.epochs}')
        except Exception as e:
            logger.warning(f'[Resume] Failed to load latest.pt: {e}; training from scratch')

    # ── 训练 ─────────────────────────────────────
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Starting CRR + 弱BC + PG + Multi-Task training (v3)")
    logger.info("=" * 60)

    result = train_offline_rl(
        se, rm, agent, tl, vl, device,
        tc.epochs, tc.batch_size, args.bc_pretrain,
        True, False, logger,             # use_bc=True, use_asa=False（M6 删除）
        reward_scale=rlc.reward_scale,
        semantic_net=sn,
        action_mod_net=amn,
        multitask_heads=mt,
        item_pop_logits=item_pop_logits,
        bc_lambda_max=rlc.bc_lambda,
        bc_warmup_epochs=3,
        early_stopping_patience=8,
        early_stopping_metric='hr@10',
        num_items=num,
        epoch_hook=lambda epoch, eval_metrics, history: _epoch_save(
            epoch, eval_metrics, history, out, se, rm, agent, sn, amn, mt, logger,
        ),
    )

    elapsed = time.time() - t0
    result['variant'] = 'full_v3'
    result['seed'] = args.seed
    result['elapsed_sec'] = elapsed

    # ── 保存训练历史 ──────────────────────────
    try:
        with open(out / 'history_seed42.json', 'w') as f:
            json.dump(result, f, indent=2, default=str)
    except Exception as e:
        logger.error(f'history save failed: {e}')

    # ── 最终 final.pt ─────────────────────────
    try:
        save_checkpoint(out / 'final.pt', se, rm, agent, sn, amn, mt,
                        tc.epochs, result.get('history', []),
                        result.get('best_score', 0.0),
                        result.get('best_epoch', 0))
        logger.info(f"final checkpoint saved: {out / 'final.pt'}")
    except Exception as e:
        logger.error(f'final save failed: {e}')

    # ── Test 评估（best.pt 加载后再评估）──────
    try:
        best_path = out / 'best.pt'
        if best_path.exists():
            load_checkpoint(best_path, se, rm, agent, sn, amn, mt, logger)
            logger.info(f"[Test] Evaluating best.pt (epoch {result.get('best_epoch', 0)})...")
        agent.eval(); se.eval()
        if sn is not None: sn.eval()
        if amn is not None: amn.eval()
        test_metrics = evaluate_agent(
            agent, se, rm, tstl, device,
            num_items=num, semantic_net=sn, action_mod_net=amn,
            item_pop_logits=item_pop_logits,
        )
        with open(out / 'test_metrics.json', 'w') as f:
            json.dump(test_metrics, f, indent=2)
        logger.info(
            f"[Test] hr@5={test_metrics.get('hr@5_policy', 0):.4f} "
            f"hr@10={test_metrics.get('hr@10_policy', 0):.4f} "
            f"hr@20={test_metrics.get('hr@20_policy', 0):.4f} | "
            f"ndcg@10={test_metrics.get('ndcg@10_policy', 0):.4f} "
            f"mrr={test_metrics.get('mrr_policy', 0):.4f} "
            f"gauc={test_metrics.get('gauc_policy', 0):.4f} | "
            f"vs random: hr@10_random={test_metrics.get('hr@10_random', 0):.4f}"
        )
    except Exception as e:
        logger.error(f'test eval failed: {e}', exc_info=True)

    logger.info(f"Training complete in {elapsed:.0f}s")
    print(f"Done. Results: {out}")


def _epoch_save(epoch, eval_metrics, history, out, se, rm, agent, sn, amn, mt, logger):
    """每 epoch 末调用：保存 latest，按 hr@10 维护 best。"""
    try:
        save_checkpoint(out / 'latest.pt', se, rm, agent, sn, amn, mt,
                        epoch, history, 0.0, 0)
        score = eval_metrics.get('hr@10_policy', 0.0) or 0.0
        best_path = out / 'best.pt'
        prev_best = -1.0
        if best_path.exists():
            try:
                prev_best = float(torch.load(best_path, map_location='cpu',
                                             weights_only=False).get('best_score', -1.0))
            except Exception:
                prev_best = -1.0
        if score > prev_best:
            save_checkpoint(best_path, se, rm, agent, sn, amn, mt,
                            epoch, history, score, epoch)
            logger.info(f'  [Save] new best: hr@10={score:.4f} @ epoch {epoch}')
    except Exception as e:
        logger.warning(f'epoch save failed @ {epoch}: {e}')


if __name__ == '__main__':
    main()
