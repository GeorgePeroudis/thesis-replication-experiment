import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

# Key metrics to test/aggregate. Extend freely.
KEY_METRICS = [
    "soft_overall_F1", "strict_overall_F1",
    "soft_distance_total", "strict_distance_total",
    "soft_relationships_F1", "strict_relationships_F1",
    "overgeneration_rate", "misclassification_rate",
    "completeness_ratio",
]


def cohen_dz(diffs):
    """Paired-samples effect size: mean(diff) / sd(diff)."""
    diffs = np.asarray(diffs, dtype=float)
    sd = diffs.std(ddof=1)
    return float(diffs.mean() / sd) if sd > 0 else 0.0


def holm_bonferroni(pvals):
    """Return Holm-adjusted p-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def paired_tests(df, metric):
    """
    For each model, pair zero-shot vs cot by exercise_id on `metric`.
    Returns a list of result dicts (one per model).
    """
    results = []
    for model, g in df.groupby("model"):
        wide = g.pivot_table(index="exercise_id", columns="strategy",
                             values=metric, aggfunc="mean")
        if not {"zero-shot", "cot"}.issubset(wide.columns):
            continue
        wide = wide.dropna(subset=["zero-shot", "cot"])
        if len(wide) < 3:
            continue
        zs = wide["zero-shot"].to_numpy()
        cot = wide["cot"].to_numpy()
        diffs = cot - zs       # positive => CoT higher

        # normality of the differences
        try:
            shapiro_p = float(stats.shapiro(diffs).pvalue) if len(diffs) >= 3 else np.nan
        except Exception:
            shapiro_p = np.nan

        # paired t-test
        try:
            t_stat, t_p = stats.ttest_rel(cot, zs)
        except Exception:
            t_stat, t_p = np.nan, np.nan

        # Wilcoxon signed-rank (needs non-zero diffs)
        try:
            if np.allclose(diffs, 0):
                w_stat, w_p = np.nan, 1.0
            else:
                w_stat, w_p = stats.wilcoxon(cot, zs)
        except Exception:
            w_stat, w_p = np.nan, np.nan

        recommended = "wilcoxon" if (not np.isnan(shapiro_p) and shapiro_p < 0.05) else "t-test"

        results.append({
            "model": model, "metric": metric, "n_pairs": len(wide),
            "mean_zero_shot": round(float(zs.mean()), 4),
            "mean_cot": round(float(cot.mean()), 4),
            "mean_diff_cot_minus_zs": round(float(diffs.mean()), 4),
            "cohen_dz": round(cohen_dz(diffs), 4),
            "shapiro_p": round(shapiro_p, 4) if not np.isnan(shapiro_p) else None,
            "t_stat": round(float(t_stat), 4) if not np.isnan(t_stat) else None,
            "t_p": round(float(t_p), 4) if not np.isnan(t_p) else None,
            "wilcoxon_stat": round(float(w_stat), 4) if not np.isnan(w_stat) else None,
            "wilcoxon_p": round(float(w_p), 4) if not np.isnan(w_p) else None,
            "recommended_test": recommended,
        })
    return results


def descriptive(df, by, metrics, out_path):
    rows = []
    for keys, g in df.groupby(by):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(by, keys))
        row["n_runs"] = len(g)
        for m in metrics:
            if m in g:
                row[f"{m}_mean"] = round(g[m].mean(), 4)
                row[f"{m}_std"] = round(g[m].std(ddof=1), 4) if len(g) > 1 else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def make_figures(df, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Soft F1 by model & strategy (grouped bars)
    piv = df.pivot_table(index="model", columns="strategy",
                         values="soft_overall_F1", aggfunc="mean")
    ax = piv.plot(kind="bar", figsize=(8, 5), rot=15)
    ax.set_ylabel("Soft overall F1"); ax.set_xlabel("")
    ax.set_title("Soft F1 by model and strategy")
    ax.legend(title="strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_softF1_model_strategy.png"), dpi=150)
    plt.close()

    # 2) Distance by strategy (boxplot)
    fig, ax = plt.subplots(figsize=(7, 5))
    data = [df[df.strategy == s]["soft_distance_total"].dropna()
            for s in ["zero-shot", "cot"] if s in df.strategy.unique()]
    labels = [s for s in ["zero-shot", "cot"] if s in df.strategy.unique()]
    try:
        ax.boxplot(data, tick_labels=labels)
    except TypeError:
        ax.boxplot(data, labels=labels)   # older matplotlib
    ax.set_ylabel("Semantic distance (Euclidean)")
    ax.set_title("Semantic distance by strategy (lower is better)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_distance_by_strategy.png"), dpi=150)
    plt.close()

    # 3) Performance degradation vs difficulty
    if "difficulty" in df:
        g = df.groupby("difficulty")["soft_overall_F1"].mean()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(g.index, g.values, marker="o")
        ax.set_xlabel("Difficulty (1=Very Easy ... 5=Very Hard)")
        ax.set_ylabel("Mean soft overall F1")
        ax.set_title("Performance vs exercise difficulty")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "fig_f1_vs_difficulty.png"), dpi=150)
        plt.close()

    # 4) Overgeneration (hallucination) by model & strategy
    piv = df.pivot_table(index="model", columns="strategy",
                         values="overgeneration_rate", aggfunc="mean")
    ax = piv.plot(kind="bar", figsize=(8, 5), rot=15)
    ax.set_ylabel("Overgeneration rate (lower is better)"); ax.set_xlabel("")
    ax.set_title("Hallucination (overgeneration) by model and strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_overgeneration.png"), dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics.csv")
    ap.add_argument("--outdir", default="stats")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.metrics)
    print(f"Loaded {len(df)} runs: {df['model'].nunique()} models, "
          f"{df['strategy'].nunique()} strategies, "
          f"{df['exercise_id'].nunique()} exercises.")

    metrics = [m for m in KEY_METRICS if m in df.columns]

    # ---- descriptive tables ----
    descriptive(df, ["model"], metrics,
                os.path.join(args.outdir, "summary_by_model.csv"))
    descriptive(df, ["strategy"], metrics,
                os.path.join(args.outdir, "summary_by_strategy.csv"))
    descriptive(df, ["model", "strategy"], metrics,
                os.path.join(args.outdir, "summary_by_model_strategy.csv"))
    if "difficulty" in df:
        descriptive(df, ["difficulty"], metrics,
                    os.path.join(args.outdir, "summary_by_difficulty.csv"))

    # ---- paired significance tests (zero-shot vs cot), per model ----
    all_tests = []
    for m in metrics:
        all_tests.extend(paired_tests(df, m))
    tests_df = pd.DataFrame(all_tests)
    if not tests_df.empty:
        # Holm correction across the recommended-test p-values
        recp = [r["wilcoxon_p"] if r["recommended_test"] == "wilcoxon"
                else r["t_p"] for r in all_tests]
        recp = [1.0 if (p is None or np.isnan(p)) else p for p in recp]
        tests_df["recommended_p"] = recp
        tests_df["holm_adjusted_p"] = holm_bonferroni(recp)
        tests_df["significant_0.05"] = tests_df["holm_adjusted_p"] < 0.05
        tests_df.to_csv(os.path.join(args.outdir, "significance_tests.csv"),
                        index=False)
        print("\nPaired tests (zero-shot vs CoT), recommended p (Holm-adj):")
        for _, r in tests_df.iterrows():
            sig = "*" if r["significant_0.05"] else " "
            print(f"  {sig} {r['model']:>14} | {r['metric']:>24} | "
                  f"diff={r['mean_diff_cot_minus_zs']:+.3f} "
                  f"dz={r['cohen_dz']:+.2f} "
                  f"p={r['recommended_p']:.3f} "
                  f"holm={r['holm_adjusted_p']:.3f} [{r['recommended_test']}]")

    # ---- figures ----
    if not args.no_figures:
        make_figures(df, args.outdir)
        print(f"\nFigures written to {args.outdir}/")

    print(f"\nAll outputs in {args.outdir}/")


if __name__ == "__main__":
    main()