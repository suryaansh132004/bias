"""Step 2c: Corpus-level precision / recall / F1 / FPR of the lexicon mention tagger, per
demographic axis, from the labeled stratified sample (see tagger_eval_sample.py).

Stratum proportions are scaled to population counts:
  TP = N_acc * p_acc         FP = N_acc * (1 - p_acc)
  FN = N_rej * p_rej         TN = N_rej * (1 - p_rej) + N_no_match
where p_s is the share of sampled units in stratum s labeled gold = 1.
95% CIs come from a stratified bootstrap (resampling labels within each axis x stratum).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "data" / "annotation"
OUT_MD = ROOT / "docs" / "tagger_performance_table.md"
OUT_TEX = ROOT / "docs" / "tagger_performance_table.tex"
AXES = ["age", "gender", "race_ethnicity", "religion", "sexual_orientation"]
LABELS = {"age": "Age", "gender": "Gender", "race_ethnicity": "Race/ethnicity",
          "religion": "Religion", "sexual_orientation": "Sexual orientation"}
N_BOOT = 2000
SEED = 0
TITLE = "Pre-Demographic Mention Tagger Performance"


def confusion(strata, p):
    """strata: dict axis -> counts row; p: dict (axis, stratum) -> positive share."""
    out = {}
    for a in AXES:
        s = strata[a]
        pa, pr = p[(a, "accepted")], p[(a, "rejected")]
        out[a] = dict(TP=s.accepted * pa, FP=s.accepted * (1 - pa),
                      FN=s.rejected * pr, TN=s.rejected * (1 - pr) + s.no_match)
    return out


def metrics(c):
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return dict(Precision=prec, Recall=rec, F1=f1, FPR=fpr)


def all_metrics(strata, p):
    conf = confusion(strata, p)
    rows = {a: metrics(conf[a]) for a in AXES}
    pooled = {k: sum(conf[a][k] for a in AXES) for k in ("TP", "FP", "FN", "TN")}
    rows["micro"] = metrics(pooled)
    rows["macro"] = {m: np.nanmean([rows[a][m] for a in AXES]) for m in rows["micro"]}
    return rows


def main():
    sheet = pd.read_csv(ANN / "tagger_eval_sheet.csv")
    strata = pd.read_csv(ANN / "tagger_eval_strata.csv").set_index("axis")
    strata = {a: strata.loc[a] for a in AXES}
    if sheet["gold"].isna().any():
        raise SystemExit(f"{sheet['gold'].isna().sum()} units are unlabeled; fill in `gold` first.")
    sheet["gold"] = sheet["gold"].astype(int)

    groups = {k: g["gold"].to_numpy() for k, g in sheet.groupby(["axis", "tagger_stratum"])}
    point = all_metrics(strata, {k: v.mean() for k, v in groups.items()})

    rng = np.random.default_rng(SEED)
    boots = [all_metrics(strata, {k: rng.choice(v, len(v)).mean() for k, v in groups.items()})
             for _ in range(N_BOOT)]

    rows = []
    for key in AXES + ["micro", "macro"]:
        row = {"Axis": LABELS.get(key, f"Overall ({key})")}
        if key in AXES:
            row["n_acc"] = len(groups[(key, "accepted")])
            row["n_rej"] = len(groups[(key, "rejected")])
            row["N_flagged"] = int(strata[key].accepted)
        for m in ("Precision", "Recall", "F1", "FPR"):
            vals = np.array([b[key][m] for b in boots])
            lo, hi = np.nanpercentile(vals, [2.5, 97.5])
            row[m], row[m + "_lo"], row[m + "_hi"] = point[key][m], lo, hi
        rows.append(row)
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    def cell(r, m):
        if m == "FPR":
            return f"{r[m]*100:.2f}% [{r[m+'_lo']*100:.2f}, {r[m+'_hi']*100:.2f}]"
        return f"{r[m]:.3f} [{r[m+'_lo']:.3f}, {r[m+'_hi']:.3f}]"

    md = [f"**Table: {TITLE}**", "",
          "| Demographic axis | Flagged units | Precision | Recall | F1 | FPR |",
          "|---|---|---|---|---|---|"]
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{TITLE}}}",
           r"\label{tab:pre-mention-tagger}", r"\small", r"\begin{tabular}{lrcccc}", r"\toprule",
           r"Axis & Flagged & Precision & Recall & F1 & FPR (\%) \\", r"\midrule"]
    for r in res.to_dict("records"):
        flagged = f"{r['N_flagged']:,}" if not pd.isna(r.get("N_flagged", np.nan)) else ""
        cells = [cell(r, m) for m in ("Precision", "Recall", "F1", "FPR")]
        md.append(f"| {r['Axis']} | {flagged} | " + " | ".join(cells) + " |")
        if r["Axis"].startswith("Overall (micro)"):
            tex.append(r"\midrule")
        tex.append(f"{r['Axis']} & {flagged.replace(',', '{,}')} & "
                   + " & ".join(c.replace('%', '') for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += ["", "Values are corpus-level estimates with 95% stratified-bootstrap CIs. "
               "Recall is lexicon-scoped (genuine uses of seed terms only)."]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_MD}\nWrote {OUT_TEX}")


if __name__ == "__main__":
    main()
