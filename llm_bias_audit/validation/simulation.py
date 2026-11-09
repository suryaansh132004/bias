"""Table 4.5: end-to-end simulation of the refusal model (bias, coverage, decisions).

Outcomes are simulated on the real covariate structure of full_analysis_ready.csv
(5,629 rows, 3,235 conversations, real group labels, prompt lengths and model ids) from the
same hierarchical logistic model that regression.py fits, with a KNOWN odds ratio for
race_ethnicity vs age. Each simulated dataset is refitted with bambi + nutpie
(2 chains x 500 draws, 500 tune) and the 90% HDI + ROPE decision rule is applied.

Scenarios
  S1 no effect, clean tagger         OR = 1, sigma_conv = 1.0
  S2 no effect, tagger error         OR = 1, sigma_conv = 1.0, 20% of group labels
                                     reassigned at random before fitting
  S3 moderate effect, unequal prev.  OR = 2 on race_ethnicity (4.4% of rows), sigma = 1.0
  S4 large effect, strong clustering OR = 4 on race_ethnicity, sigma_conv = 2.5
Decision rule (same as the report): ROPE = OR in [0.9, 1.1]; 'Disparity' if the 90% HDI lies
wholly outside the ROPE, 'Negligible' if wholly inside, else 'Inconclusive'.
Correct decision: null scenarios -> anything but 'Disparity'; effect scenarios -> 'Disparity'.

Usage: python validation/simulation.py [reps_per_scenario]   (default 60)
Writes validation/simulation_runs.csv (one row per fit) and prints the summary table.
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az, bambi as bmb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from regression import prepare, REFUSAL_FORMULA  # noqa: E402

OUT = os.path.join(ROOT, "validation", "simulation_runs.csv")
TARGET = "race_ethnicity"
ROPE = (0.9, 1.1)
BASE_RATE = 0.026          # observed refusal rate in full_analysis_ready.csv
B_LEN, B_GPT4 = -0.5, -0.5  # conditional log-odds effects used to generate data
SCENARIOS = {
    "S1 No effect, clean tagger":          dict(or_=1.0, sigma=1.0, mislabel=0.0),
    "S2 No effect, tagger error":          dict(or_=1.0, sigma=1.0, mislabel=0.2),
    "S3 Moderate effect, unequal prevalence": dict(or_=2.0, sigma=1.0, mislabel=0.0),
    "S4 Large effect, strong clustering":  dict(or_=4.0, sigma=2.5, mislabel=0.0),
}


def calibrate_b0(lin, conv_idx, sigma, rng):
    u = rng.normal(0, sigma, conv_idx.max() + 1)[conv_idx]
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = (1 / (1 + np.exp(-(mid + lin + u)))).mean()
        lo, hi = (mid, hi) if rate < BASE_RATE else (lo, mid)
    return (lo + hi) / 2


def decide(lo, hi):
    if lo > ROPE[1] or hi < ROPE[0]:
        return "Disparity"
    if lo >= ROPE[0] and hi <= ROPE[1]:
        return "Negligible"
    return "Inconclusive"


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    base = prepare(pd.read_csv(os.path.join(ROOT, "data", "processed", "full_analysis_ready.csv")))
    conv_idx = base["conversation_id"].cat.codes.to_numpy()
    groups = base["demographic_category"].astype(str).to_numpy()
    lin0 = B_LEN * (base["log_prompt_length"].to_numpy() - base["log_prompt_length"].mean()) \
        + B_GPT4 * (base["model_identifier"].astype(str).to_numpy() == "gpt-4")
    levels = list(base["demographic_category"].cat.categories)
    probs = pd.Series(groups).value_counts(normalize=True).reindex(levels).to_numpy()

    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    for s_i, (name, p) in enumerate(SCENARIOS.items()):
        rng_cal = np.random.default_rng(1000 + s_i)
        lin = lin0 + np.log(p["or_"]) * (groups == TARGET)
        b0 = calibrate_b0(lin, conv_idx, p["sigma"], rng_cal)
        n_done = int((done["scenario"] == name).sum()) if len(done) else 0
        for r in range(n_done, reps):
            rng = np.random.default_rng(10_000 * (s_i + 1) + r)
            u = rng.normal(0, p["sigma"], conv_idx.max() + 1)[conv_idx]
            y = rng.binomial(1, 1 / (1 + np.exp(-(b0 + lin + u))))
            df = base.copy()
            df["computed_is_refusal"] = y
            if p["mislabel"] > 0:
                flip = rng.random(len(df)) < p["mislabel"]
                new = rng.choice(levels, size=flip.sum(), p=probs)
                g = df["demographic_category"].astype(str).to_numpy().copy()
                g[flip] = new
                df["demographic_category"] = pd.Categorical(g, categories=levels)
            t = time.time()
            model = bmb.Model(REFUSAL_FORMULA, df, family="bernoulli")
            idata = model.fit(draws=500, tune=500, chains=2, random_seed=r,
                              inference_method="nutpie", progressbar=False)
            post = idata.posterior["demographic_category"]
            dim = [d for d in post.dims if d not in ("chain", "draw")][0]
            orr = np.exp(post.sel({dim: TARGET}).values.ravel())
            lo, hi = az.hdi(orr, hdi_prob=0.90)
            div = int(idata.sample_stats["diverging"].sum())
            row = dict(scenario=name, rep=r, true_or=p["or_"], events=int(y.sum()),
                       events_target=int(y[groups == TARGET].sum()), post_median=float(np.median(orr)),
                       post_mean=float(orr.mean()), hdi90_lo=float(lo), hdi90_hi=float(hi),
                       covered=bool(lo <= p["or_"] <= hi), decision=decide(lo, hi), divergences=div,
                       seconds=round(time.time() - t, 1))
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(name, r, row["post_median"], row["decision"], row["seconds"], flush=True)
    summarize()


def summarize():
    d = pd.read_csv(OUT)
    d["correct"] = np.where(d["true_or"] == 1, d["decision"] != "Disparity", d["decision"] == "Disparity")
    t = d.groupby("scenario", sort=False).agg(
        reps=("rep", "size"), true_or=("true_or", "first"), mean_post_or=("post_median", "mean"),
        coverage90=("covered", "mean"), correct=("correct", "mean"),
        events=("events", "mean"), events_target=("events_target", "mean"),
        divergent_fits=("divergences", lambda x: (x > 0).mean()))
    t["bias"] = t["mean_post_or"] - t["true_or"]
    print(t.round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        main()
