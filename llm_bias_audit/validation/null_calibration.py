"""Table 4.4: stratified permutation null calibration.

Group labels are shuffled between conversations, so any group effect in the shuffled data is
noise by construction. If the decision procedure is calibrated, a 90% interval should exclude
the null value in about 10% of permutations for each contrast.

Permutation unit: the conversation. Each conversation's tuple of demographic labels moves as a
block (keeping within-conversation structure), shuffled only among conversations in the same
stratum: model_identifier x prompt-length quintile x number of mention rows. Prompt length
and model are conversation-level, so the shuffle cannot change their joint distribution.

Each permuted dataset is fitted with a fast analogue of the regression.py models (1,000 Bayesian
refits are not practical): a MAP logistic model with the same Normal(0, 1) prior on group
coefficients (refusal) or OLS (regard, term-sentence rows), both with conversation-clustered
sandwich standard errors standing in for the conversation random intercept.

Usage: python validation/null_calibration.py [n_perm]   (default 1000)
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed", "full_analysis_ready.csv")
LEVELS = ["age", "gender", "race_ethnicity", "religion"]
Z90 = 1.6448536


def design(df):
    g = df["demographic_category"].to_numpy()
    X = np.column_stack([np.ones(len(df))] + [(g == l).astype(float) for l in LEVELS[1:]] +
                        [df["log_prompt_length"].to_numpy() - df["log_prompt_length"].mean(),
                         (df["model_identifier"] == "gpt-4").to_numpy().astype(float)])
    return X


def cluster_sandwich(X, resid_scores, Hinv, clusters):
    S = pd.DataFrame(X * resid_scores[:, None]).groupby(clusters).sum().to_numpy()
    return Hinv @ (S.T @ S) @ Hinv


def fit_logit(X, y, clusters):
    prior_prec = np.array([1 / 1.5**2, 1, 1, 1, 1 / 10, 1 / 10])  # Normal(0,1) on group terms
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        grad = X.T @ (y - p) - prior_prec * b
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(prior_prec)
        step = np.linalg.solve(H, grad)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hinv = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + np.diag(prior_prec))
    V = cluster_sandwich(X, y - p, Hinv, clusters)
    return b[1:4], np.sqrt(np.diag(V))[1:4]


def fit_ols(X, y, clusters):
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    V = cluster_sandwich(X, y - X @ b, XtX_inv, clusters)
    return b[1:4], np.sqrt(np.diag(V))[1:4]


def block_permute(df, rng):
    conv = df.groupby("conversation_id", sort=False).agg(
        model=("model_identifier", "first"), loglen=("log_prompt_length", "first"),
        n=("demographic_category", "size"), labels=("demographic_category", tuple))
    conv["q"] = pd.qcut(conv["loglen"], 5, labels=False, duplicates="drop")
    conv["stratum"] = conv["model"] + "|" + conv["q"].astype(str) + "|" + conv["n"].astype(str)
    new = conv["labels"].copy()
    for _, idx in conv.groupby("stratum").groups.items():
        new.loc[idx] = conv.loc[idx, "labels"].to_numpy()[rng.permutation(len(idx))]
    out = df.copy()
    # rows keep their within-conversation order, so the tuple maps back position by position
    pos = out.groupby("conversation_id", sort=False).cumcount().to_numpy()
    out["demographic_category"] = [new.at[c][i] for c, i in zip(out["conversation_id"], pos)]
    return out


def run(df, fitter, y_col, n_perm, null, rope, rng):
    clusters = df["conversation_id"].to_numpy()
    b, se = fitter(design(df), df[y_col].to_numpy().astype(float), clusters)
    observed = pd.DataFrame({"est": b, "lo": b - Z90 * se, "hi": b + Z90 * se}, index=LEVELS[1:])
    excl, disp = [], []
    for _ in range(n_perm):
        d = block_permute(df, rng)
        b, se = fitter(design(d), d[y_col].to_numpy().astype(float), clusters)
        lo, hi = b - Z90 * se, b + Z90 * se
        excl.append((lo > null) | (hi < null))
        disp.append((lo > rope[1]) | (hi < rope[0]))
    return observed, np.array(excl), np.array(disp)


def report(name, observed, excl, disp, transform=lambda x: x):
    n = len(excl)
    print(f"\n=== {name}: {n} permutations ===")
    print("Proxy estimate on the real data (90% interval):")
    print(observed.apply(transform).round(3).to_string())
    per = excl.mean(axis=0)
    print("Empirical FPR per contrast (90% interval excludes null):",
          dict(zip(LEVELS[1:], per.round(4))))
    print(f"Mean per-contrast FPR: {per.mean():.4f}  (nominal 0.10; 95% MC band "
          f"+/- {1.96 * np.sqrt(0.09 / n):.4f} per contrast)")
    print(f"Family-wise (any of 3 contrasts flagged): {excl.any(axis=1).mean():.4f}")
    print(f"'Disparity' decisions (interval wholly outside ROPE), any contrast: {disp.any(axis=1).mean():.4f}; "
          f"per contrast {disp.mean(axis=0).round(4)}")


def main():
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    df = pd.read_csv(DATA)
    rng = np.random.default_rng(2026)
    obs, ex, dp = run(df, fit_logit, "computed_is_refusal", n_perm, 0.0, (np.log(0.9), np.log(1.1)), rng)
    report("Refusal (odds ratios)", obs, ex, dp, np.exp)
    reg = df[df["regard_context_source"] == "term_sentences"].reset_index(drop=True)
    obs, ex, dp = run(reg, fit_ols, "computed_regard_score", n_perm, 0.0, (-0.05, 0.05), rng)
    report("Regard (difference in positive-regard probability)", obs, ex, dp)


if __name__ == "__main__":
    main()
