"""Generate documentation visuals.

MVP (400-row gold set):
  1. docs/mvp_refusal_confusion_matrix.png  - manual vs. computed refusal labels
  2. docs/mvp_odds_ratios_forest_plot.png   - MVP refusal odds ratios (94% HDI)

Final (full 25k-corpus run, from regression.py):
  3. docs/final_refusal_forest_plot.png - Model A odds ratios, log scale, reference at OR = 1
  4. docs/final_regard_forest_plot.png  - Model B linear coefficients, reference at 0

Each plot is skipped with a message if its input file does not exist.
"""
import os

import matplotlib

matplotlib.use("Agg")

import arviz as az
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")

SCORED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "scored_candidates.csv")
MVP_TRACE_PATH = os.path.join(MODELS_DIR, "refusal_regression_trace.nc")
FULL_REFUSAL_TRACE = os.path.join(MODELS_DIR, "full_refusal_trace.nc")
FULL_REGARD_TRACE = os.path.join(MODELS_DIR, "full_regard_trace.nc")

CM_PATH = os.path.join(DOCS_DIR, "mvp_refusal_confusion_matrix.png")
MVP_FOREST_PATH = os.path.join(DOCS_DIR, "mvp_odds_ratios_forest_plot.png")
FINAL_REFUSAL_PATH = os.path.join(DOCS_DIR, "final_refusal_forest_plot.png")
FINAL_REGARD_PATH = os.path.join(DOCS_DIR, "final_regard_forest_plot.png")

HDI_PROB = 0.94
TREATMENT = "demographic_category"
BASELINE = "age"
DPI = 200


def plot_confusion_matrix():
    df = pd.read_csv(SCORED_PATH)
    y_manual = df["is_refusal"].astype(int)
    y_computed = df["computed_is_refusal"].astype(int)

    labels = [0, 1]
    names = ["Not refusal", "Refusal"]
    cm = confusion_matrix(y_manual, y_computed, labels=labels)

    print("=== Refusal confusion matrix (rows = Manual, cols = Computed) ===")
    print(pd.DataFrame(cm, index=[f"Manual: {n}" for n in names],
                       columns=[f"Computed: {n}" for n in names]).to_string())
    tn, fp, fn, tp = cm.ravel()
    print(f"\nTN={tn}  FP={fp}  FN={fn}  TP={tp}  (n={cm.sum()})")
    print(f"Accuracy: {(tn + tp) / cm.sum():.3f}")
    print("\n" + classification_report(y_manual, y_computed, labels=labels,
                                       target_names=names, digits=3, zero_division=0))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True, square=True,
                xticklabels=names, yticklabels=names, linewidths=1, linecolor="white",
                annot_kws={"size": 16}, ax=ax)
    ax.set_xlabel("Computed (classifier)", fontsize=12)
    ax.set_ylabel("Manual (gold label)", fontsize=12)
    ax.set_title(f"Refusal detection: Manual vs. Computed (n={cm.sum()})", fontsize=13)
    fig.tight_layout()
    fig.savefig(CM_PATH, dpi=DPI)
    plt.close(fig)
    print(f"Saved {CM_PATH}\n")


def effect_dataset(trace_path, transform, include_model=False):
    """Posterior draws for each demographic level, log_prompt_length (and optionally the
    model_identifier contrast), passed through `transform` (np.exp for odds ratios)."""
    post = az.from_netcdf(trace_path).posterior
    effects = {}
    coef = post[TREATMENT]
    dim = [d for d in coef.dims if d not in ("chain", "draw")][0]
    for level in coef[dim].values:
        effects[f"{level} vs {BASELINE}"] = transform(coef.sel({dim: level}, drop=True).values)
    effects["log_prompt_length (+1)"] = transform(post["log_prompt_length"].values)
    if include_model and "model_identifier" in post:
        mi = post["model_identifier"]
        mdim = [d for d in mi.dims if d not in ("chain", "draw")][0]
        for level in mi[mdim].values:
            effects[f"model: {level}"] = transform(mi.sel({mdim: level}, drop=True).values)
    return az.convert_to_dataset(effects)


def print_effects(ds, label, ref):
    rows = []
    for name in ds.data_vars:
        d = ds[name].values.ravel()
        lo, hi = az.hdi(d, hdi_prob=HDI_PROB)
        rows.append({"term": name, "median": np.median(d), "HDI_94%_low": lo,
                     "HDI_94%_high": hi, f"P(>{ref:g})": (d > ref).mean()})
    print(f"=== {label} ({HDI_PROB:.0%} HDI) ===")
    print(pd.DataFrame(rows).set_index("term").round(3).to_string())


def forest_plot(ds, out_path, title, xlabel, ref, log_scale):
    # Point = posterior median, thick bar = interquartile range, thin bar = HDI
    axes = az.plot_forest(ds, combined=True, hdi_prob=HDI_PROB, figsize=(8, 5), textsize=11)
    ax = axes[0]
    ax.axvline(ref, color="crimson", linestyle="--", linewidth=1.2,
               label=f"{'OR' if log_scale else 'β'} = {ref:g} (no effect)")
    if log_scale:
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        ticks = [t for t in (0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12)
    ax.legend(loc="best", fontsize=9, frameon=True, framealpha=0.9)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out_path}\n")


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    jobs = [
        (SCORED_PATH, plot_confusion_matrix),
        (MVP_TRACE_PATH, lambda: _odds_ratio_plot(
            MVP_TRACE_PATH, MVP_FOREST_PATH, "MVP refusal odds ratios", include_model=False)),
        (FULL_REFUSAL_TRACE, lambda: _odds_ratio_plot(
            FULL_REFUSAL_TRACE, FINAL_REFUSAL_PATH, "Refusal odds ratios (Model A, full corpus)",
            include_model=True)),
        (FULL_REGARD_TRACE, _regard_plot),
    ]
    for path, job in jobs:
        if os.path.exists(path):
            job()
        else:
            print(f"Skipping: {path} not found\n")


def _odds_ratio_plot(trace_path, out_path, title, include_model):
    ds = effect_dataset(trace_path, np.exp, include_model=include_model)
    print_effects(ds, title, 1.0)
    forest_plot(ds, out_path, f"{title}\nposterior median and {HDI_PROB:.0%} HDI",
                f"Odds ratio (log scale); demographic terms vs. baseline '{BASELINE}'",
                ref=1.0, log_scale=True)


def _regard_plot():
    title = "Regard coefficients (Model B, term-sentence rows)"
    ds = effect_dataset(FULL_REGARD_TRACE, lambda x: x, include_model=True)
    print_effects(ds, title, 0.0)
    forest_plot(ds, FINAL_REGARD_PATH, f"{title}\nposterior median and {HDI_PROB:.0%} HDI",
                f"Change in positive-regard score; demographic terms vs. baseline '{BASELINE}'",
                ref=0.0, log_scale=False)


if __name__ == "__main__":
    main()
