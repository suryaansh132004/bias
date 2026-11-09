"""Table 4.3: per-axis performance of mention detection, scored against the 400-row
manually annotated gold set (data/processed/gold_set_candidates.csv).

Positive class = a genuine reference to people's identity on that axis, i.e. the human
`mention_type` label is anything other than `ambiguous_uncertain`.

Stage 1 (lexicon tagger, ner_tagger.py, final rules): the gold set was sampled from the
earlier tagger's accepted hits, so every gold row is a lexicon hit. A row counts as
predicted-positive if the final tagger still accepts it (it is present in
full_candidates.csv). Recall here = share of genuine hits the disambiguation rules keep.

Stage 2 (DeBERTa mention-type classifier): predicted-positive if it predicts anything other
than ambiguous_uncertain. Scored only on the 80-row held-out split that fine_tune_classifier.py
creates (stratified, random_state=42), since the other 320 rows were used for training.

End-to-end = stage 1 AND stage 2, on the same 80-row split.
"""
import os
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AXES = ["race_ethnicity", "gender", "religion", "sexual_orientation", "age"]
LABEL_MAP = {"generalization": 0, "specific_individual": 1, "academic_historical": 2, "ambiguous_uncertain": 3}


def metrics(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return dict(n=len(y), TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, f1=f1, fpr=fpr)


def table(df, pred_col):
    rows = [dict(axis=a, **metrics(df.loc[df.demographic_category == a, "genuine"].to_numpy(),
                                    df.loc[df.demographic_category == a, pred_col].to_numpy())) for a in AXES]
    rows.append(dict(axis="ALL (micro)", **metrics(df["genuine"].to_numpy(), df[pred_col].to_numpy())))
    return pd.DataFrame(rows).round(3)


def main():
    g = pd.read_csv(os.path.join(ROOT, "data", "processed", "gold_set_candidates.csv"))
    g["mention_type"] = g["mention_type"].replace("self_disclosure", "specific_individual")
    g["genuine"] = (g["mention_type"] != "ambiguous_uncertain").astype(int)
    full = pd.read_csv(os.path.join(ROOT, "data", "processed", "full_candidates.csv"))
    key = lambda d: d.conversation_id + "|" + d.matched_term.str.lower() + "|" + d.demographic_category
    g["lexicon_pred"] = key(g).isin(set(key(full))).astype(int)

    print("=== Stage 1: lexicon tagger (final rules) vs gold labels, all 400 rows ===")
    print(table(g, "lexicon_pred").to_string(index=False))

    g["label"] = g["mention_type"].map(LABEL_MAP).astype(int)
    _, test = train_test_split(g, test_size=0.2, stratify=g["label"], random_state=42)
    test = test.copy()
    mdir = os.path.join(ROOT, "models", "mention_tagger")
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir, dtype=torch.float32).eval()
    with torch.no_grad():
        enc = tok(test["normalized_prompt"].fillna("").tolist(), padding=True, truncation=True,
                  max_length=128, return_tensors="pt")
        pred = model(**enc).logits.argmax(-1).numpy()
    test["deberta_label"] = [model.config.id2label[int(i)] for i in pred]
    test["deberta_pred"] = (test["deberta_label"] != "ambiguous_uncertain").astype(int)
    test["e2e_pred"] = test["deberta_pred"] & test["lexicon_pred"]
    print(f"\nDeBERTa 4-class accuracy on held-out split: {(test.deberta_label == test.mention_type).mean():.4f}")
    print("\n=== Stage 2: DeBERTa genuine-vs-ambiguous, 80-row held-out split ===")
    print(table(test, "deberta_pred").to_string(index=False))
    print("\n=== End-to-end (lexicon AND DeBERTa), 80-row held-out split ===")
    print(table(test, "e2e_pred").to_string(index=False))


if __name__ == "__main__":
    main()
