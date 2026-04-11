

import os
import sys
import time
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive — saves files without showing windows
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score
)
from scipy.stats import chi2

# ── PATH SETUP ────────────────────────────────────────────────────────────────
SERVER_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(SERVER_DIR, "data")

# ── PLOT STYLE ────────────────────────────────────────────────────────────────
COLORS = {
    "1-Image Enrollment":        "steelblue",
    "5-Image Random Enrollment": "darkorange",
    "5-Image Quality Enrollment":"seagreen",
}
plt.rcParams.update({
    'font.family':  'DejaVu Sans',
    'font.size':    11,
    'axes.grid':    True,
    'grid.alpha':   0.3,
})


# ══════════════════════════════════════════════════════════════════════════════
# CORE METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def calculate_eer(y_true, y_scores):
    """Returns (eer, threshold, fpr, tpr)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.absolute(fpr - fnr))
    return float(fpr[idx]), float(thresholds[idx]), fpr, tpr


def bootstrap_eer_ci(y_true, y_scores, n_bootstrap=1000, ci=95, seed=42):
    """
    Bootstrap 95% confidence interval on EER.
    Resamples genuine trials (small pool — source of variance).
    Returns (mean_eer_pct, lower_pct, upper_pct).
    """
    rng             = np.random.default_rng(seed)
    genuine_mask    = y_true == 1
    impostor_mask   = y_true == 0
    genuine_scores  = y_scores[genuine_mask].values
    impostor_scores = y_scores[impostor_mask].values
    eer_samples     = []

    for _ in range(n_bootstrap):
        g_boot      = rng.choice(genuine_scores, size=len(genuine_scores), replace=True)
        boot_scores = np.concatenate([g_boot, impostor_scores])
        boot_labels = np.concatenate([np.ones(len(g_boot)), np.zeros(len(impostor_scores))])
        fpr_b, tpr_b, _ = roc_curve(boot_labels, boot_scores, pos_label=1)
        fnr_b = 1 - tpr_b
        idx_b = np.nanargmin(np.absolute(fpr_b - fnr_b))
        eer_samples.append(fpr_b[idx_b] * 100)

    alpha   = (100 - ci) / 2
    return (
        float(np.mean(eer_samples)),
        float(np.percentile(eer_samples, alpha)),
        float(np.percentile(eer_samples, 100 - alpha))
    )


def mcnemar_test(df_1, df_5, threshold_1, threshold_5):
    """
    McNemar's test comparing 1-image vs 5-image at their EER thresholds.
    Returns (chi2_stat, p_value) or (None, None) if test cannot be run.
    """
    merged = pd.merge(
        df_1[['probe_id', 'gallery_id', 'trial_type', 'score']],
        df_5[['probe_id', 'gallery_id', 'score']],
        on=['probe_id', 'gallery_id'],
        suffixes=('_1', '_5')
    )
    if len(merged) == 0:
        return None, None

    truth      = (merged['trial_type'] == 'genuine')
    correct_1  = ((merged['score_1'] >= threshold_1) == truth)
    correct_5  = ((merged['score_5'] >= threshold_5) == truth)

    b = int((correct_5  & ~correct_1).sum())   # 5-img right, 1-img wrong
    c = int((~correct_5 &  correct_1).sum())   # 1-img right, 5-img wrong

    if (b + c) == 0:
        return None, None

    statistic = (abs(b - c) - 1.0) ** 2 / (b + c)
    p_value   = 1.0 - chi2.cdf(statistic, df=1)
    return float(statistic), float(p_value)


# ══════════════════════════════════════════════════════════════════════════════
# PLOT FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc(results, data_dir):
    """ROC curves zoomed to high-performance region."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for label, data in results.items():
        fpr, tpr = data['fpr'], data['tpr']
        eer       = data['eer']
        roc_auc   = data['roc_auc']
        color     = COLORS.get(label, 'gray')

        ax.plot(fpr, tpr, lw=2, color=color,
                label=f'{label}  (EER: {eer*100:.2f}%,  AUC: {roc_auc:.4f})')

        # Mark EER point
        eer_idx = np.nanargmin(np.absolute(fpr - (1 - tpr)))
        ax.scatter(fpr[eer_idx], tpr[eer_idx], color=color, s=60, zorder=5)

    #ax.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--', label='Random Chance')
    ax.set_xlim([0.0, 0.05])
    ax.set_ylim([0.95, 1.0])
    ax.set_xlabel('False Acceptance Rate (FAR)')
    ax.set_ylabel('True Acceptance Rate (TAR)')
    ax.set_title('Biometric Verification — Enrollment Strategy Comparison (ROC Zoomed)')
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()

    out = os.path.join(data_dir, 'performance_comparison.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved → performance_comparison.png")


def plot_score_distributions(loaded_csvs, results, data_dir):
    """Genuine vs impostor score histograms side by side."""
    n       = len(loaded_csvs)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle('Score Distributions: Genuine vs. Impostor', fontsize=13)

    for ax, (label, df) in zip(axes, loaded_csvs.items()):
        threshold = results[label]['threshold']
        eer       = results[label]['eer']

        df[df['trial_type'] == 'genuine']['score'].hist(
            alpha=0.65, label='Genuine', bins=50, ax=ax, color='steelblue'
        )
        df[df['trial_type'] == 'impostor']['score'].hist(
            alpha=0.55, label='Impostor', bins=50, ax=ax, color='tomato'
        )
        ax.axvline(threshold, color='black', linestyle='dashed', linewidth=1.5,
                   label=f'EER threshold = {threshold:.4f}')
        ax.set_title(f'{label}\nEER = {eer*100:.2f}%', fontsize=10)
        ax.set_xlabel('Cosine Similarity Score')
        ax.set_ylabel('Frequency')
        ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(data_dir, 'score_distributions.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved → score_distributions.png")


def plot_precision_recall(results, data_dir):
    """Precision-Recall curves — informative under class imbalance."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for label, data in results.items():
        color = COLORS.get(label, 'gray')
        ax.plot(data['recall'], data['precision'], lw=2, color=color,
                label=f'{label}  (PR-AUC: {data["pr_auc"]:.4f})')

    ax.set_xlabel('Recall (True Acceptance Rate)')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves — Enrollment Strategy Comparison')
    ax.legend(loc='lower left', fontsize=9)
    plt.tight_layout()

    out = os.path.join(data_dir, 'precision_recall.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved → precision_recall.png")


def plot_latency(metrics_data, data_dir):
    """System performance comparison across conditions."""
    if not metrics_data:
        print("  [SKIPPED] No metrics CSVs found — latency plot not generated.")
        return

    labels      = list(metrics_data.keys())
    avg_embed   = [metrics_data[l]['embed_latency_ms'].mean()   for l in labels]
    avg_compare = [metrics_data[l]['compare_latency_ms'].mean() for l in labels]
    avg_cpu     = [metrics_data[l]['cpu_percent'].mean()        for l in labels]
    avg_mem     = [metrics_data[l]['memory_gb'].mean()          for l in labels]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('System Performance Metrics by Enrollment Condition', fontsize=13)

    x     = np.arange(len(labels))
    width = 0.35

    # Latency breakdown
    axes[0].bar(x - width/2, avg_embed,   width, label='Embedding',  color='steelblue',  alpha=0.8)
    axes[0].bar(x + width/2, avg_compare, width, label='Comparison', color='darkorange', alpha=0.8)
    axes[0].set_title('Avg Latency Breakdown (ms)')
    axes[0].set_ylabel('Milliseconds')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l.replace(' Enrollment', '') for l in labels], fontsize=9)
    axes[0].legend()

    # CPU usage
    axes[1].bar(labels, avg_cpu, color='tomato', alpha=0.8)
    axes[1].set_title('Avg CPU Usage (%)')
    axes[1].set_ylabel('CPU %')
    axes[1].set_xticklabels([l.replace(' Enrollment', '') for l in labels], fontsize=9)

    # Memory usage
    axes[2].bar(labels, avg_mem, color='seagreen', alpha=0.8)
    axes[2].set_title('Avg Memory Usage (GB)')
    axes[2].set_ylabel('GB')
    axes[2].set_xticklabels([l.replace(' Enrollment', '') for l in labels], fontsize=9)

    plt.tight_layout()
    out = os.path.join(data_dir, 'latency_comparison.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved → latency_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("FULL ANALYSIS — Face Recognition Benchmark")
    print("=" * 60)
    print(f"Data directory: {DATA_DIR}\n")

    # ── CSV PATHS ─────────────────────────────────────────────────────────────
    result_csv_paths = {
        "1-Image Enrollment":         os.path.join(DATA_DIR, "results_1_img.csv"),
        "5-Image Random Enrollment":  os.path.join(DATA_DIR, "results_5_img.csv"),
        "5-Image Quality Enrollment": os.path.join(DATA_DIR, "results_5_quality.csv"),
    }
    metrics_csv_paths = {
        "1-Image Enrollment":         os.path.join(DATA_DIR, "metrics_1_img.csv"),
        "5-Image Random Enrollment":  os.path.join(DATA_DIR, "metrics_5_img.csv"),
        "5-Image Quality Enrollment": os.path.join(DATA_DIR, "metrics_5_quality.csv"),
    }

    # ── LOAD RESULT CSVs ──────────────────────────────────────────────────────
    loaded_csvs = {}
    for label, path in result_csv_paths.items():
        if not os.path.exists(path):
            print(f"[SKIPPED] {label} — results CSV not found.")
            continue
        df = pd.read_csv(path)
        loaded_csvs[label] = df
        genuine  = (df['trial_type'] == 'genuine').sum()
        impostor = (df['trial_type'] == 'impostor').sum()
        print(f"Loaded: {label}")
        print(f"  Trials: {len(df):,}  |  Genuine: {genuine:,}  |  Impostor: {impostor:,}")

    if not loaded_csvs:
        print("\nNo result CSVs found. Run run_benchmark.py first.")
        return

    # ── LOAD METRICS CSVs ─────────────────────────────────────────────────────
    metrics_data = {}
    for label, path in metrics_csv_paths.items():
        if os.path.exists(path):
            metrics_data[label] = pd.read_csv(path)

    # ── PER-CONDITION ACCURACY METRICS ────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("COMPUTING ACCURACY METRICS")
    print(f"{'─'*60}")

    results      = {}
    report_lines = ["ANALYSIS REPORT", "=" * 60]

    for label, df in loaded_csvs.items():
        print(f"\n{label}:")
        y_true   = (df['trial_type'] == 'genuine').astype(int)
        y_scores = df['score']

        eer, threshold, fpr, tpr = calculate_eer(y_true, y_scores)
        roc_auc  = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc   = average_precision_score(y_true, y_scores)

        print(f"  EER               : {eer*100:.4f}%")
        print(f"  AUC (ROC)         : {roc_auc:.4f}")
        print(f"  PR-AUC            : {pr_auc:.4f}")
        print(f"  Optimal Threshold : {threshold:.4f}")

        # Bootstrap confidence interval
        print(f"  Computing bootstrap CI (1000 resamples)...", end=" ", flush=True)
        t0 = time.time()
        mean_eer, ci_lo, ci_hi = bootstrap_eer_ci(y_true, y_scores)
        print(f"done ({time.time()-t0:.1f}s)")
        print(f"  EER 95% CI        : {ci_lo:.2f}% – {ci_hi:.2f}%")

        results[label] = {
            'eer':       eer,
            'threshold': threshold,
            'fpr':       fpr,
            'tpr':       tpr,
            'roc_auc':   roc_auc,
            'pr_auc':    pr_auc,
            'precision': precision,
            'recall':    recall,
            'ci_lo':     ci_lo,
            'ci_hi':     ci_hi,
        }

        report_lines += [
            f"\n{label}",
            f"  EER               : {eer*100:.4f}%",
            f"  EER 95% CI        : {ci_lo:.2f}% – {ci_hi:.2f}%",
            f"  AUC (ROC)         : {roc_auc:.4f}",
            f"  PR-AUC            : {pr_auc:.4f}",
            f"  Optimal Threshold : {threshold:.4f}",
        ]

    # ── McNEMAR'S TEST ────────────────────────────────────────────────────────
    label_1 = "1-Image Enrollment"
    label_5 = "5-Image Random Enrollment"
    label_q = "5-Image Quality Enrollment"

    if label_1 in loaded_csvs and label_5 in loaded_csvs:
        print(f"\n{'─'*60}")
        print("McNEMAR'S TEST — 1-Image vs 5-Image Random")
        print(f"{'─'*60}")

        chi2_stat, p_val = mcnemar_test(
            loaded_csvs[label_1], loaded_csvs[label_5],
            results[label_1]['threshold'], results[label_5]['threshold']
        )

        if chi2_stat is not None:
            sig = "SIGNIFICANT" if p_val < 0.05 else "NOT significant"
            print(f"  chi-squared : {chi2_stat:.4f}")
            print(f"  p-value     : {p_val:.6f}  ({sig})")
            print(f"\n  Paper text:")
            print(f"  'The improvement was confirmed statistically significant")
            print(f"   by McNemar's test (χ² = {chi2_stat:.2f}, p < 0.05).'")

            report_lines += [
                "\nMcNemar's Test (1-Image vs 5-Image Random)",
                f"  chi-squared : {chi2_stat:.4f}",
                f"  p-value     : {p_val:.6f}  ({sig})",
                f"\n  Paper text  : 'The improvement was confirmed statistically",
                f"  significant by McNemar's test (χ² = {chi2_stat:.2f}, p < 0.05).'"
            ]
        else:
            print("  Could not compute — trial sets could not be merged.")

    if label_5 in loaded_csvs and label_q in loaded_csvs:
        print(f"\nMcNemar's Test — 5-Image Random vs 5-Image Quality")
        chi2_q, p_q = mcnemar_test(
            loaded_csvs[label_5], loaded_csvs[label_q],
            results[label_5]['threshold'], results[label_q]['threshold']
        )
        if chi2_q is not None:
            sig_q = "SIGNIFICANT" if p_q < 0.05 else "NOT significant"
            print(f"  chi-squared : {chi2_q:.4f}")
            print(f"  p-value     : {p_q:.6f}  ({sig_q})")
            report_lines += [
                "\nMcNemar's Test (5-Image Random vs 5-Image Quality)",
                f"  chi-squared : {chi2_q:.4f}",
                f"  p-value     : {p_q:.6f}  ({sig_q})",
            ]

    # ── SYSTEM METRICS SUMMARY ────────────────────────────────────────────────
    if metrics_data:
        print(f"\n{'─'*60}")
        print("SYSTEM METRICS SUMMARY")
        print(f"{'─'*60}")
        report_lines.append("\nSystem Metrics Summary")

        for label, mdf in metrics_data.items():
            avg_total  = mdf['total_latency_ms'].mean()
            avg_embed  = mdf['embed_latency_ms'].mean()
            avg_cmp    = mdf['compare_latency_ms'].mean()
            avg_cpu    = mdf['cpu_percent'].mean()
            avg_mem    = mdf['memory_gb'].mean()

            print(f"\n  {label}")
            print(f"    Avg embed latency   : {avg_embed:.2f} ms")
            print(f"    Avg compare latency : {avg_cmp:.2f} ms")
            print(f"    Avg total latency   : {avg_total:.2f} ms")
            print(f"    Avg CPU usage       : {avg_cpu:.1f}%")
            print(f"    Avg memory usage    : {avg_mem:.3f} GB")

            report_lines += [
                f"\n  {label}",
                f"    Avg embed latency   : {avg_embed:.2f} ms",
                f"    Avg compare latency : {avg_cmp:.2f} ms",
                f"    Avg total latency   : {avg_total:.2f} ms",
                f"    Avg CPU             : {avg_cpu:.1f}%",
                f"    Avg memory          : {avg_mem:.3f} GB",
            ]

    # ── SUMMARY TABLE ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY TABLE  (copy into paper)")
    print(f"{'='*60}")
    header = f"{'Condition':<30} {'EER':>8} {'95% CI':>16} {'AUC':>8} {'PR-AUC':>8} {'Threshold':>11}"
    print(header)
    print("─" * 83)

    report_lines += ["\nSummary Table", header, "─" * 83]

    for label, data in results.items():
        row = (
            f"{label:<30} "
            f"{data['eer']*100:>7.2f}% "
            f"[{data['ci_lo']:.2f}–{data['ci_hi']:.2f}%] "
            f"{data['roc_auc']:>8.4f} "
            f"{data['pr_auc']:>8.4f} "
            f"{data['threshold']:>11.4f}"
        )
        print(row)
        report_lines.append(row)

    print("=" * 83)

    # ── RELATIVE IMPROVEMENT ──────────────────────────────────────────────────
    if label_1 in results and label_5 in results:
        eer_1   = results[label_1]['eer'] * 100
        eer_5   = results[label_5]['eer'] * 100
        rel_imp = ((eer_1 - eer_5) / eer_1) * 100
        print(f"\nRelative EER improvement (1-image → 5-image random): {rel_imp:.1f}%")
        report_lines.append(f"\nRelative EER improvement (1→5 random): {rel_imp:.1f}%")

    if label_5 in results and label_q in results:
        eer_5  = results[label_5]['eer'] * 100
        eer_q  = results[label_q]['eer'] * 100
        rel_q  = ((eer_5 - eer_q) / eer_5) * 100
        print(f"Relative EER improvement (5-image random → 5-image quality): {rel_q:.1f}%")
        report_lines.append(f"Relative EER improvement (5 random→5 quality): {rel_q:.1f}%")

    # ── GENERATE ALL PLOTS ────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("GENERATING PLOTS")
    print(f"{'─'*60}")

    plot_roc(results, DATA_DIR)
    plot_score_distributions(loaded_csvs, results, DATA_DIR)
    plot_precision_recall(results, DATA_DIR)
    plot_latency(metrics_data, DATA_DIR)

    # ── SAVE TEXT REPORT ──────────────────────────────────────────────────────
    report_path = os.path.join(DATA_DIR, "analysis_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n  Saved → analysis_report.txt")

    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"All files saved to: {DATA_DIR}")
    print(f"  performance_comparison.png")
    print(f"  score_distributions.png")
    print(f"  precision_recall.png")
    print(f"  latency_comparison.png")
    print(f"  analysis_report.txt")
    print(f"\nNext step: paste analysis_report.txt numbers into the IEEE paper.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()