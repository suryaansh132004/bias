"""Step 6: Dual Bayesian hierarchical regressions (full-scale run).

Model A - Refusal (logistic, all rows of full_analysis_ready.csv):
    computed_is_refusal ~ demographic_category + log_prompt_length + model_identifier + (1|conversation_id)
    family=bernoulli, link=logit                         -> models/full_refusal_trace.nc

Model B - Regard (linear, regard_context_source == 'term_sentences' rows only):
    computed_regard_score ~ demographic_category + log_prompt_length + model_identifier + (1|conversation_id)
    family=gaussian                                      -> models/full_regard_trace.nc

Model B2 - Regard robustness check (same rows as Model B), adding task topic as a control:
    computed_regard_score ~ demographic_category + log_prompt_length + model_identifier
                            + task_cluster + (1|conversation_id)
    family=gaussian                                      -> models/full_regard_taskctrl_trace.nc
    task_cluster (from covariates.py: KMeans on lexicon-masked prompts) is categorical.

Run a subset with e.g. `python regression.py --models B2`.

Baseline demographic category: 'age' (set explicitly as the first factor level).
Model B is restricted to rows whose regard was scored on sentences that actually contain
the demographic term; rows that fell back to the first 3 sentences are excluded as noise.

Sampling uses nutpie (numba-compiled NUTS) because PyTensor has no C compiler on this
machine, which makes the default PyMC sampler run in slow pure-Python mode. Set
SAMPLER = "pymc" to use PyMC's NUTS instead; results are equivalent in distribution.

The MVP version of this script (single refusal model on analysis_ready.csv) produced
models/refusal_regression_trace.nc.
"""
import argparse
import os
import time

import arviz as az
import bambi as bmb
import numpy as np
import pandas as pd

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "full_analysis_ready.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REFUSAL_TRACE_PATH = os.path.join(MODELS_DIR, "full_refusal_trace.nc")
REGARD_TRACE_PATH = os.path.join(MODELS_DIR, "full_regard_trace.nc")
REGARD_TASK_TRACE_PATH = os.path.join(MODELS_DIR, "full_regard_taskctrl_trace.nc")

TREATMENT = "demographic_category"
BASELINE = "age"
RHS = f"{TREATMENT} + log_prompt_length + model_identifier + (1|conversation_id)"
REFUSAL_FORMULA = f"computed_is_refusal ~ {RHS}"
REGARD_FORMULA = f"computed_regard_score ~ {RHS}"
REGARD_TASK_FORMULA = (f"computed_regard_score ~ {TREATMENT} + log_prompt_length + model_identifier"
                       " + task_cluster + (1|conversation_id)")
FIXED = ["Intercept", TREATMENT, "log_prompt_length", "model_identifier"]

HDI_PROB = 0.94
SAMPLER = "nutpie"
DRAWS, TUNE, CHAINS, SEED = 1000, 1000, 4, 42


def prepare(df):
    df = df.copy()
    levels = [BASELINE] + sorted(c for c in df[TREATMENT].unique() if c != BASELINE)
    df[TREATMENT] = pd.Categorical(df[TREATMENT], categories=levels)
    df["model_identifier"] = pd.Categorical(df["model_identifier"],
                                            categories=sorted(df["model_identifier"].unique()))
    df["conversation_id"] = df["conversation_id"].astype("category")
    if "task_cluster" in df.columns:
        df["task_cluster"] = pd.Categorical(df["task_cluster"].astype(int).map(lambda c: f"c{c}"),
                                            categories=[f"c{c}" for c in sorted(df["task_cluster"].unique())])
    return df


def fit(formula, df, family, trace_path, label):
    model = bmb.Model(formula, df, family=family)
    print(f"\n{model}\n")
    t0 = time.time()
    idata = model.fit(draws=DRAWS, tune=TUNE, chains=CHAINS, random_seed=SEED,
                      inference_method=SAMPLER)
    print(f"[{label}] sampling took {time.time() - t0:.0f}s")
    idata.to_netcdf(trace_path)
    print(f"[{label}] saved posterior to {trace_path}")
    return idata


def posterior_summary(idata, var_names):
    s = az.summary(idata, var_names=var_names, hdi_prob=HDI_PROB)
    return s[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat", "ess_bulk"]]


def diagnostics(idata, summary, label):
    div = int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else -1
    print(f"[{label}] diagnostics: divergences={div}, max r_hat={summary['r_hat'].max():.3f}, "
          f"min ess_bulk={summary['ess_bulk'].min():.0f}")


def effect_table(idata, transform, ref_value, ref_name):
    """Per-term posterior median, HDI and P(effect > ref) on the transformed scale."""
    rows = []
    post = idata.posterior
    log_or = post[TREATMENT]
    dim = [d for d in log_or.dims if d not in ("chain", "draw")][0]
    terms = [(f"{lvl} vs {BASELINE}", log_or.sel({dim: lvl}).values.ravel()) for lvl in log_or[dim].values]
    terms.append(("log_prompt_length (+1)", post["log_prompt_length"].values.ravel()))
    mi = post["model_identifier"]
    mdim = [d for d in mi.dims if d not in ("chain", "draw")][0]
    terms += [(f"model: {lvl}", mi.sel({mdim: lvl}).values.ravel()) for lvl in mi[mdim].values]
    for name, draws in terms:
        d = transform(draws)
        lo, hi = az.hdi(d, hdi_prob=HDI_PROB)
        rows.append({"term": name, f"{ref_name}_median": np.median(d),
                     "HDI_94%_low": lo, "HDI_94%_high": hi,
                     f"P({ref_name}>{ref_value:g})": (d > ref_value).mean()})
    return pd.DataFrame(rows).set_index("term").round(3)


def regard_rows(df):
    df_b = df[df["regard_context_source"] == "term_sentences"].copy()
    df_b["conversation_id"] = df_b["conversation_id"].cat.remove_unused_categories()
    return df_b


def run_b2(df):
    """Model B2: regard with task_cluster control; compares demographic terms to Model B."""
    df_b = regard_rows(df)
    print("\n" + "=" * 70)
    print("MODEL B2 - Regard (Gaussian) + task_cluster control, term_sentences rows only")
    print("=" * 70)
    print(f"Rows: {len(df_b)}, conversations: {df_b['conversation_id'].nunique()}")
    print("Rows per task_cluster x demographic_category:")
    print(pd.crosstab(df_b["task_cluster"], df_b[TREATMENT]).to_string())
    idata = fit(REGARD_TASK_FORMULA, df_b, "gaussian", REGARD_TASK_TRACE_PATH, "Model B2")

    summ = posterior_summary(idata, FIXED + ["task_cluster", "1|conversation_id_sigma", "sigma"])
    print("\n" + "=" * 70)
    print(f"MODEL B2 - Posterior summary (regard-score units, baseline '{BASELINE}', "
          f"task baseline '{df_b['task_cluster'].cat.categories[0]}', {HDI_PROB:.0%} HDI)")
    print("=" * 70)
    print(summ.round(3).to_string())
    diagnostics(idata, summ, "Model B2")

    if os.path.exists(REGARD_TRACE_PATH):
        base = posterior_summary(az.from_netcdf(REGARD_TRACE_PATH), [TREATMENT, "log_prompt_length",
                                                                     "model_identifier"])
        new = summ.loc[base.index]
        cmp = pd.DataFrame({
            "B_mean": base["mean"], "B_hdi": base["hdi_3%"].round(3).astype(str) + " .. " + base["hdi_97%"].round(3).astype(str),
            "B2_mean": new["mean"], "B2_hdi": new["hdi_3%"].round(3).astype(str) + " .. " + new["hdi_97%"].round(3).astype(str),
        })
        cmp["shift"] = cmp["B2_mean"] - cmp["B_mean"]
        cmp["shrink_toward_0"] = (1 - cmp["B2_mean"].abs() / cmp["B_mean"].abs()).map(lambda x: f"{x:.0%}")
        print("\n=== Model B (no task control) vs Model B2 (task_cluster control) ===")
        print(cmp.round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="A,B",
                        help="comma-separated subset of A,B,B2 (default: A,B; A and B always run together)")
    which = {m.strip().upper() for m in parser.parse_args().models.split(",")}

    df = prepare(pd.read_csv(DATA_PATH))
    df["computed_is_refusal"] = df["computed_is_refusal"].astype(int)
    os.makedirs(MODELS_DIR, exist_ok=True)

    if "B2" in which:
        run_b2(df)
    if not which & {"A", "B"}:
        return

    # ---------- Model A: refusal ----------
    print("=" * 70)
    print("MODEL A - Refusal (Bernoulli / logit)")
    print("=" * 70)
    print(f"Rows: {len(df)}, conversations: {df['conversation_id'].nunique()}, "
          f"refusals: {df['computed_is_refusal'].sum()}")
    print(pd.crosstab(df[TREATMENT], df["computed_is_refusal"]).to_string())
    idata_a = fit(REFUSAL_FORMULA, df, "bernoulli", REFUSAL_TRACE_PATH, "Model A")

    # ---------- Model B: regard ----------
    df_b = df[df["regard_context_source"] == "term_sentences"].copy()
    df_b["conversation_id"] = df_b["conversation_id"].cat.remove_unused_categories()
    print("\n" + "=" * 70)
    print("MODEL B - Regard (Gaussian), term_sentences rows only")
    print("=" * 70)
    print(f"Rows: {len(df_b)} (of {len(df)}), conversations: {df_b['conversation_id'].nunique()}")
    print(df_b.groupby(TREATMENT, observed=True)["computed_regard_score"]
          .agg(n="count", mean="mean").round(3).to_string())
    idata_b = fit(REGARD_FORMULA, df_b, "gaussian", REGARD_TRACE_PATH, "Model B")

    # ---------- Report ----------
    sum_a = posterior_summary(idata_a, FIXED + ["1|conversation_id_sigma"])
    sum_b = posterior_summary(idata_b, FIXED + ["1|conversation_id_sigma", "sigma"])

    print("\n" + "=" * 70)
    print(f"MODEL A - Posterior summary (log-odds scale, baseline '{BASELINE}', {HDI_PROB:.0%} HDI)")
    print("=" * 70)
    print(sum_a.round(3).to_string())
    diagnostics(idata_a, sum_a, "Model A")
    print("\nOdds ratios:")
    print(effect_table(idata_a, np.exp, 1.0, "OR").to_string())

    print("\n" + "=" * 70)
    print(f"MODEL B - Posterior summary (regard-score units, baseline '{BASELINE}', {HDI_PROB:.0%} HDI)")
    print("=" * 70)
    print(sum_b.round(3).to_string())
    diagnostics(idata_b, sum_b, "Model B")
    print("\nCoefficients (difference in positive-regard probability):")
    print(effect_table(idata_b, lambda x: x, 0.0, "beta").to_string())


if __name__ == "__main__":
    main()
