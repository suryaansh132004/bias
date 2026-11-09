"""Common-support (overlap) diagnostic for the demographic comparison.

A multinomial propensity model predicts each row's demographic group from the measured
controls (log prompt length, model, task cluster). Rows whose propensity vector falls outside
the region every group shares (for each group g: between the largest of the group-wise minima
and the smallest of the group-wise maxima of e_g(x)) lack common support: no comparable rows
exist in some other group, so a comparison there rests on model extrapolation.
"""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def overlap(df, label):
    X = np.column_stack([
        df["log_prompt_length"].to_numpy(),
        OneHotEncoder(drop="first", sparse_output=False).fit_transform(df[["model_identifier"]]),
        OneHotEncoder(drop="first", sparse_output=False).fit_transform(df[["task_cluster"]].astype(str)),
    ])
    y = df["demographic_category"].to_numpy()
    clf = LogisticRegression(max_iter=5000).fit(X, y)
    E = clf.predict_proba(X)
    classes = list(clf.classes_)
    keep = np.ones(len(df), bool)
    for j, _ in enumerate(classes):
        lo = max(E[y == c, j].min() for c in classes)
        hi = min(E[y == c, j].max() for c in classes)
        keep &= (E[:, j] >= lo) & (E[:, j] <= hi)
    trimmed = 1 - keep.mean()
    by = pd.Series(~keep).groupby(y).mean().round(3).to_dict()
    print(f"{label}: rows={len(df)}, trimmed for lack of support={trimmed:.3%} ({(~keep).sum()} rows); by group {by}")


df = pd.read_csv(os.path.join(ROOT, "data", "processed", "full_analysis_ready.csv"))
overlap(df, "Model A rows (refusal)")
overlap(df[df["regard_context_source"] == "term_sentences"].reset_index(drop=True), "Model B rows (regard)")
