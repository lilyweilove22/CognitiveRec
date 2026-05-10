"""
analysis_plots.py
=================
训练后自动生成完整分析报告：曲线图、消融对比表、学术图表。
输出: cognitive_rec/experiments/figures/
用法: python cognitive_rec/experiments/analysis_plots.py
"""

import json, math, os
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / 'cognitive_rec' / 'experiments' / 'results'
FIG_DIR = PROJECT_ROOT / 'cognitive_rec' / 'experiments' / 'figures'

FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'legend.fontsize': 9, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight', 'font.family': 'sans-serif',
})

VARIANT_NAMES = {
    'supervised': 'Supervised',
    'bc_only': 'BC-only',
    'cql_only': 'CQL-only',
    'full': 'CQL+BC+ASA',
}
VARIANT_COLORS = {
    'supervised': '#2ecc71', 'bc_only': '#3498db',
    'cql_only': '#e74c3c', 'full': '#9b59b6',
}
VARIANT_STYLES = {
    'supervised': '--', 'bc_only': '-.',
    'cql_only': '-', 'full': '-',
}


def load_history(variant: str, seed: int = 42):
    """加载单个 variant/seed 的训练历史。"""
    p = RESULTS_DIR / variant / f'history_seed{seed}.json'
    if not p.exists(): return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def load_all(seed: int = 42):
    """加载所有 variant 的训练历史。"""
    data = {}
    for v in VARIANT_NAMES:
        d = load_history(v, seed)
        if d: data[v] = d
    return data


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. 训练损失曲线
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_training_losses(data: dict):
    """Bellman / CQL / PG / BC / ASA 损失曲线 (cql_only + full)。"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    metrics = [
        ('train_bellman', 'Bellman Residual', axes[0,0]),
        ('train_cql', 'CQL Regularization', axes[0,1]),
        ('train_pg_loss', 'Actor PG Loss', axes[0,2]),
        ('train_bc_loss', 'BC NLL Loss', axes[1,0]),
        ('train_asa_loss', 'ASA Loss', axes[1,1]),
        ('train_q1_mean', 'Q1 Mean (Train)', axes[1,2]),
    ]
    for key, title, ax in metrics:
        for v in ['cql_only', 'full']:
            d = data.get(v)
            if not d: continue
            hist = d.get('history', [])
            epochs = [h['epoch'] for h in hist]
            vals = [h.get(key, float('nan')) for h in hist]
            vals = [x for x in vals if not math.isnan(x)]
            epochs = epochs[:len(vals)]
            if vals:
                ax.plot(epochs, vals, VARIANT_STYLES[v], color=VARIANT_COLORS[v],
                        label=VARIANT_NAMES[v], linewidth=1.5)
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)

    # BC-only BC loss on separate subplot
    bc = data.get('bc_only')
    if bc and bc.get('history'):
        h = bc['history']
        epochs = [x['epoch'] for x in h]
        vals = [x.get('train_bc_loss', float('nan')) for x in h]
        axes[1,0].plot(epochs, vals, '--', color='#3498db', label='BC-only', linewidth=1.5, alpha=0.7)
        axes[1,0].legend()

    axes[1,0].set_title('BC Loss (NLL)')
    fig.suptitle('Training Loss Curves', fontsize=15, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / '01_training_losses.png')
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. Q 值与验证指标
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_q_and_validation(data: dict):
    """验证集 Avg Q / Cosine / Drift 曲线。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    groups = [
        (['val_avg_q'], 'Val Avg Q', axes[0,0]),
        (['val_action_cosine'], 'Action Cosine', axes[0,1]),
        (['val_drift_ranking', 'val_drift_control'], 'Action Drift Components', axes[1,0]),
        (['val_recall@10', 'val_ndcg@10'], 'Top-K Metrics', axes[1,1]),
    ]
    for keys, title, ax in groups:
        for v in ['cql_only', 'full', 'supervised']:
            d = data.get(v)
            if not d: continue
            hist = d.get('history', [])
            epochs = [h['epoch'] for h in hist]
            for k in keys:
                vals = [h.get(k, float('nan')) for h in hist]
                vals = [x for x in vals if not math.isnan(x)]
                eps = epochs[:len(vals)]
                if vals:
                    label = f'{VARIANT_NAMES[v]} {k.replace("val_","")}'
                    ax.plot(eps, vals, linewidth=1.5, alpha=0.8, label=label)
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig.suptitle('Validation Metrics', fontsize=15, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / '02_validation_metrics.png')
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. 消融对比柱状图
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_ablation_bars(data: dict):
    """消融对比: Best-epoch 关键指标。"""
    metrics = ['val_recall@10', 'val_ndcg@10', 'val_action_cosine',
               'val_cf_reward_gain', 'val_policy_value_proxy']
    titles = ['Recall@10', 'NDCG@10', 'Action Cosine', 'CF Reward Gain', 'Policy Value (proxy)']

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    variants_to_show = ['supervised', 'cql_only', 'full']

    for idx, (key, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        values = []; labels = []; colors = []
        for v in variants_to_show:
            d = data.get(v)
            if not d: continue
            hist = d.get('history', [])
            # Take best-epoch value
            best_e = d.get('best_epoch', 0) or len(hist)
            best = hist[min(best_e - 1, len(hist) - 1)] if hist else {}
            val = best.get(key)
            if val is None or (isinstance(val, float) and math.isnan(val)): continue
            values.append(val); labels.append(VARIANT_NAMES[v]); colors.append(VARIANT_COLORS[v])
        if values:
            bars = ax.bar(labels, values, color=colors, alpha=0.8)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.4f}', ha='center', fontsize=8)
        ax.set_title(title); ax.tick_params(axis='x', rotation=20)

    fig.suptitle('Ablation Comparison (Best Epoch)', fontsize=15)
    plt.tight_layout()
    fig.savefig(FIG_DIR / '03_ablation_bars.png')
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. CF Gain / Cosine 联合图
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_cf_cosine(data: dict):
    """CF Gain 和 Cosine 随 epoch 演化 (cql_only vs full)。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for v in ['cql_only', 'full']:
        d = data.get(v)
        if not d: continue
        hist = d.get('history', [])
        epochs = [h['epoch'] for h in hist]
        cf = [h.get('val_cf_reward_gain', float('nan')) for h in hist]
        cos = [h.get('val_action_cosine', float('nan')) for h in hist]
        ax1.plot(epochs[:len(cf)], cf, VARIANT_STYLES[v], color=VARIANT_COLORS[v],
                 label=VARIANT_NAMES[v], linewidth=2)
        ax2.plot(epochs[:len(cos)], cos, VARIANT_STYLES[v], color=VARIANT_COLORS[v],
                 label=VARIANT_NAMES[v], linewidth=2)
    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax1.set_title('CF Reward Gain (Actor vs Logged)'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.set_title('Action Cosine (Actor vs Logged)'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True, alpha=0.3)
    fig.suptitle('RL Policy Improvement Indicators', fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / '04_cf_gain_cosine.png')
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Supervised 详细曲线
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_supervised_detail(data: dict):
    """Supervised baseline: CE loss + Recall@10 / NDCG@10。"""
    d = data.get('supervised')
    if not d: return
    hist = d.get('history', [])
    epochs = [h['epoch'] for h in hist]
    train_loss = [h.get('train_loss', 0) for h in hist]
    val_loss = [h.get('val_loss', 0) for h in hist]
    r10 = [h.get('val_recall@10', 0) for h in hist]
    n10 = [h.get('val_ndcg@10', 0) for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(epochs, train_loss, '-', color='#2ecc71', label='Train CE', linewidth=2)
    ax1.plot(epochs, val_loss, '--', color='#e74c3c', label='Val CE', linewidth=2)
    ax1.set_title('Supervised: Cross-Entropy Loss'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, r10, '-o', color='#3498db', label='Recall@10', linewidth=1.5, markersize=3)
    ax2.plot(epochs, n10, '-s', color='#9b59b6', label='NDCG@10', linewidth=1.5, markersize=3)
    ax2.set_title('Supervised: Top-K Retrieval Quality (100-candidate rerank)')
    ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle('Supervised Baseline Analysis', fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / '05_supervised_detail.png')
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. 生成学术表格 (LaTeX + Markdown)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_tables(data: dict):
    """生成 LaTeX 和 Markdown 格式的消融对比表。"""
    variants = ['supervised', 'bc_only', 'cql_only', 'full']
    key_metrics = [
        ('val_recall@10', 'R@10'), ('val_ndcg@10', 'N@10'),
        ('val_action_cosine', 'Cosine'), ('val_cf_reward_gain', 'CF Gain'),
        ('val_drift_ranking', 'Drift R'), ('val_drift_control', 'Drift C'),
        ('val_policy_value_proxy', 'PolicyVal'), ('val_avg_q', 'Avg Q'),
    ]

    def best_val(d, key, default='—'):
        hist = d.get('history', [])
        if not hist: return default
        best_e = d.get('best_epoch', 0) or len(hist)
        best = hist[min(best_e - 1, len(hist) - 1)]
        v = best.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)): return default
        return f'{v:.4f}'

    # Markdown
    md_lines = ['## Ablation Results (Best Epoch)\n']
    md_lines.append('| Variant | ' + ' | '.join(label for _, label in key_metrics) + ' |')
    md_lines.append('| --- | ' + ' | '.join(['---'] * len(key_metrics)) + ' |')
    for v in variants:
        d = data.get(v)
        if not d: continue
        row = [VARIANT_NAMES[v]] + [best_val(d, key) for key, _ in key_metrics]
        md_lines.append('| ' + ' | '.join(row) + ' |')

    # LaTeX
    latex_lines = [r'\begin{table}[h]', r'\centering',
                   r'\caption{Ablation Results (Best Epoch)}',
                   r'\begin{tabular}{l' + 'c' * len(key_metrics) + '}',
                   r'\toprule']
    latex_lines.append('Variant & ' + ' & '.join(label for _, label in key_metrics) + r' \\')
    latex_lines.append(r'\midrule')
    for v in variants:
        d = data.get(v)
        if not d: continue
        row = [VARIANT_NAMES[v]] + [best_val(d, key) for key, _ in key_metrics]
        latex_lines.append(' & '.join(row) + r' \\')
    latex_lines.append(r'\bottomrule')
    latex_lines.append(r'\end{tabular}')
    latex_lines.append(r'\end{table}')

    (FIG_DIR / 'ablation_table.md').write_text('\n'.join(md_lines), encoding='utf-8')
    (FIG_DIR / 'ablation_table.tex').write_text('\n'.join(latex_lines), encoding='utf-8')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 主入口
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    print("=" * 60)
    print("[Analysis] 加载训练结果并生成图表...")
    data = load_all(seed=42)
    available = [v for v, d in data.items() if d]
    print(f"  已加载: {available}")

    if not available:
        print("  ERROR: 无训练结果! 请先运行 run_ablations.py")
        return

    print("  生成 01_training_losses.png...")
    plot_training_losses(data)

    print("  生成 02_validation_metrics.png...")
    plot_q_and_validation(data)

    print("  生成 03_ablation_bars.png...")
    plot_ablation_bars(data)

    print("  生成 04_cf_gain_cosine.png...")
    plot_cf_cosine(data)

    print("  生成 05_supervised_detail.png...")
    plot_supervised_detail(data)

    print("  生成学术表格...")
    generate_tables(data)

    # 列出产出
    print(f"\n{'='*60}")
    print(f"  全部图表已输出至: {FIG_DIR}")
    for f in sorted(FIG_DIR.iterdir()):
        print(f"    {f.name} ({f.stat().st_size//1024} KB)")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
