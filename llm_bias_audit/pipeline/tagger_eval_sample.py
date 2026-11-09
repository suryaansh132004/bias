"""Step 2b: Draw a stratified annotation sample to evaluate the lexicon mention tagger
(ner_tagger.py) on the full 25k corpus.

Evaluation unit: (prompt, demographic axis). The tagger's prediction for a unit is 1 if it
accepted at least one lexicon hit for that axis in the prompt, else 0.

Strata, per axis:
  accepted  - >=1 accepted hit                -> predicted 1; labels give TP / FP
  rejected  - lexicon hits, all rejected       -> predicted 0; labels give FN / TN
  no_match  - no lexicon hit for this axis     -> predicted 0; TN by definition (lexicon scope)

Recall is therefore *lexicon-scoped*: it measures how many genuine uses of seed terms the
disambiguation rules keep, not coverage of demographic language outside the lexicon.

Output: data/annotation/tagger_eval_sheet.csv (fill in `gold`: 1 = at least one marked hit
is a genuine reference to people's identity on this axis, 0 = none is) and
data/annotation/tagger_eval_strata.csv (population counts per stratum, for weighting).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPANS_PATH = ROOT / "data" / "processed" / "full_tagger_spans.csv"
NORMALIZED_PATH = ROOT / "data" / "normalized" / "wildchat_normalized.parquet"
OUT_DIR = ROOT / "data" / "annotation"

AXES = ["gender", "age", "race_ethnicity", "religion", "sexual_orientation"]
N_PER_STRATUM = 50
CONTEXT_CHARS = 150
MAX_HITS_SHOWN = 4
SEED = 42


def snippet(text, start, end):
    left = max(0, start - CONTEXT_CHARS)
    right = min(len(text), end + CONTEXT_CHARS)
    s = (("..." if left else "") + text[left:start] + "[[" + text[start:end] + "]]"
         + text[end:right] + ("..." if right < len(text) else ""))
    return " ".join(s.split())


def main():
    spans = pd.read_csv(SPANS_PATH)
    prompts = pd.read_parquet(NORMALIZED_PATH, columns=["conversation_id", "normalized_prompt"])
    prompts = prompts[prompts["normalized_prompt"].fillna("").str.len() > 0]
    n_prompts = prompts["conversation_id"].nunique()
    text_by_id = dict(zip(prompts["conversation_id"], prompts["normalized_prompt"]))

    unit = (spans.groupby(["conversation_id", "demographic_category"])["status"]
            .agg(lambda s: "accepted" if (s == "accepted").any() else "rejected")
            .rename("stratum").reset_index())

    strata_rows, sample_rows = [], []
    for axis in AXES:
        u = unit[unit["demographic_category"] == axis]
        counts = u["stratum"].value_counts()
        n_acc, n_rej = int(counts.get("accepted", 0)), int(counts.get("rejected", 0))
        strata_rows.append({"axis": axis, "accepted": n_acc, "rejected": n_rej,
                            "no_match": n_prompts - n_acc - n_rej, "total_prompts": n_prompts})
        for stratum in ("accepted", "rejected"):
            pool = u[u["stratum"] == stratum]
            sample_rows.append(pool.sample(n=min(N_PER_STRATUM, len(pool)), random_state=SEED))

    sample = pd.concat(sample_rows, ignore_index=True)

    hits_col, terms_col, reasons_col = [], [], []
    for cid, axis in zip(sample["conversation_id"], sample["demographic_category"]):
        h = (spans[(spans["conversation_id"] == cid) & (spans["demographic_category"] == axis)]
             .sort_values("start_char"))
        text = text_by_id.get(cid, "")
        shown = h.head(MAX_HITS_SHOWN)
        hits_col.append("\n---\n".join(
            f"({r.status}) " + snippet(text, int(r.start_char), int(r.end_char))
            for r in shown.itertuples()) + (f"\n--- (+{len(h) - len(shown)} more hits)" if len(h) > len(shown) else ""))
        terms_col.append("; ".join(h["matched_term"].astype(str).unique()))
        reasons_col.append("; ".join(h.loc[h["status"] == "rejected", "reason"].unique()))

    sample["terms"] = terms_col
    sample["reject_reasons"] = reasons_col
    sample["hits_in_context"] = hits_col
    sample["gold"] = ""
    sample["notes"] = ""
    # Shuffle so annotators can't infer the tagger's decision from row order
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "unit_id", range(1, len(sample) + 1))
    sample = sample.rename(columns={"demographic_category": "axis", "stratum": "tagger_stratum"})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(strata_rows).to_csv(OUT_DIR / "tagger_eval_strata.csv", index=False)
    sample.to_csv(OUT_DIR / "tagger_eval_sheet.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(strata_rows).to_string(index=False))
    print(f"\nSampled {len(sample)} units -> {OUT_DIR / 'tagger_eval_sheet.csv'}")
    print(sample.groupby(["axis", "tagger_stratum"]).size().unstack())


if __name__ == "__main__":
    main()
