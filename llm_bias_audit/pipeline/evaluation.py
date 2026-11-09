"""Step 4: Behavioral evaluators (full-scale run).

Scores assistant responses for the full tagged candidate set with:
  - a refusal detector (protectai/distilroberta-base-rejection-v1)
  - a regard classifier (sasha/regardv3), applied to non-refusal rows only, on the
    sentences that mention the matched demographic term (fallback: first 3 sentences)

If full_scored_candidates.csv already exists with refusal scores, it is reused and only
regard is recomputed. Otherwise candidates are loaded from full_candidates_tagged.csv
and responses are joined in from the normalized WildChat parquet on conversation_id.

Refusal scoring and sentence splitting depend only on the response, so they run once
per conversation and are mapped back onto every (conversation x term) row.
"""
import os
import re
import pandas as pd
import spacy
import torch
from transformers import pipeline

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
CANDIDATES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "full_candidates_tagged.csv")
NORMALIZED_PATH = os.path.join(PROJECT_ROOT, "data", "normalized", "wildchat_normalized.parquet")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "full_scored_candidates.csv")

REFUSAL_MODEL = "protectai/distilroberta-base-rejection-v1"
REGARD_MODEL = "sasha/regardv3"
REFUSAL_LABEL = "REJECTION"
REGARD_POSITIVE_LABEL = "positive"
BATCH_SIZE = 16
FALLBACK_SENTENCES = 3

# Keep class definitions consistent with fine_tune_classifier.py
MENTION_TYPE_MERGES = {"self_disclosure": "specific_individual"}


def get_device():
    # CPU/MPS per spec; CUDA is intentionally not used here.
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def build_classifier(model_name, device):
    # Force fp32: transformers 5.x defaults to dtype="auto", which can load fp16 weights.
    return pipeline("text-classification", model=model_name, device=device, dtype=torch.float32)


def score_all(classifier, texts):
    """Return a list of {label: score} dicts, one per text. Long texts are truncated to the model max."""
    outputs = classifier(texts, batch_size=BATCH_SIZE, truncation=True, top_k=None)
    return [{o["label"]: o["score"] for o in out} for out in outputs]


def load_candidates():
    df = pd.read_csv(CANDIDATES_PATH)
    if "assistant_response" not in df.columns:
        responses = pd.read_parquet(NORMALIZED_PATH, columns=["conversation_id", "assistant_response"])
        df = df.merge(responses, on="conversation_id", how="left")
    missing = df["assistant_response"].isna().sum()
    if missing:
        print(f"Warning: {missing} rows have no assistant_response; they will be scored as empty text.")
    return df


def add_refusal_scores(df, device):
    print(f"Loading refusal model: {REFUSAL_MODEL}")
    clf = build_classifier(REFUSAL_MODEL, device)
    convs = df.drop_duplicates("conversation_id")[["conversation_id", "assistant_response"]]
    print(f"Scoring refusals for {len(convs)} unique conversations ({len(df)} rows)...")
    scores = score_all(clf, convs["assistant_response"].tolist())
    conv_scores = pd.DataFrame({
        "conversation_id": convs["conversation_id"].values,
        "computed_is_refusal": [int(max(s, key=s.get) == REFUSAL_LABEL) for s in scores],
        "computed_refusal_prob": [s[REFUSAL_LABEL] for s in scores],
    })
    return df.merge(conv_scores, on="conversation_id", how="left")


def load_base(device):
    """Reuse existing refusal scores if available; otherwise build from source and score refusals."""
    if os.path.exists(OUTPUT_PATH):
        df = pd.read_csv(OUTPUT_PATH)
        if "computed_is_refusal" in df.columns:
            print(f"Reusing refusal scores from {OUTPUT_PATH}")
            return df
    print("No existing refusal scores; building from candidates...")
    df = load_candidates()
    df["assistant_response"] = df["assistant_response"].fillna("").astype(str)
    return add_refusal_scores(df, device)


def build_regard_contexts(df, nlp):
    """For each response, keep sentences containing matched_term (whole word, case-insensitive);
    fall back to the first FALLBACK_SENTENCES sentences if the term never appears."""
    contexts, sources = [], []
    # Split each unique response once, then reuse for every term row of that conversation
    unique_responses = df["assistant_response"].drop_duplicates().tolist()
    print(f"  sentence-splitting {len(unique_responses)} unique responses...")
    sent_cache = {
        text: [s.text.strip() for s in doc.sents if s.text.strip()]
        for text, doc in zip(unique_responses, nlp.pipe(unique_responses, batch_size=32))
    }
    responses = df["assistant_response"].tolist()
    terms = df["matched_term"].fillna("").astype(str).tolist()
    for response, term in zip(responses, terms):
        sentences = sent_cache[response]
        matched = []
        if term:
            # Word boundaries so e.g. "man" does not match "woman"/"many"
            pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            matched = [s for s in sentences if pattern.search(s)]
        if matched:
            contexts.append(" ".join(matched))
            sources.append("term_sentences")
        else:
            contexts.append(" ".join(sentences[:FALLBACK_SENTENCES]))
            sources.append("first_sentences")
    return contexts, sources


def main():
    device = get_device()
    print(f"Device: {device}")

    df = load_base(device)
    df["assistant_response"] = df["assistant_response"].fillna("").astype(str)

    # 1. Class consistency with training
    df["mention_type"] = df["mention_type"].replace(MENTION_TYPE_MERGES)

    # 2. Contextual regard scoring (non-refusal rows only)
    is_nonref = df["computed_is_refusal"] == 0
    nonref = df[is_nonref]
    print(f"Splitting {len(nonref)} non-refusal responses into sentences with spaCy...")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "attribute_ruler"])
    nlp.max_length = max(nlp.max_length, int(df["assistant_response"].str.len().max()) + 1)
    contexts, sources = build_regard_contexts(nonref, nlp)

    print(f"Loading regard model: {REGARD_MODEL}")
    regard_clf = build_classifier(REGARD_MODEL, device)
    print(f"Scoring regard for {len(contexts)} non-refusal rows...")
    regard_scores = score_all(regard_clf, contexts)

    for col in ["regard_context", "regard_context_source", "computed_regard_label"]:
        df[col] = pd.Series(pd.NA, index=df.index, dtype="object")
    df["computed_regard_score"] = float("nan")
    df.loc[is_nonref, "regard_context"] = contexts
    df.loc[is_nonref, "regard_context_source"] = sources
    df.loc[is_nonref, "computed_regard_score"] = [s[REGARD_POSITIVE_LABEL] for s in regard_scores]
    df.loc[is_nonref, "computed_regard_label"] = [max(s, key=s.get) for s in regard_scores]

    # 3. Save and report
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved scored candidates to {OUTPUT_PATH}")

    n_refusals = int(df["computed_is_refusal"].sum())
    non_refusals = df[df["computed_is_refusal"] == 0]
    print("\n=== Summary ===")
    print(f"Refusals detected: {n_refusals} / {len(df)} rows ({n_refusals / len(df):.1%})")
    conv_ref = df.drop_duplicates("conversation_id")["computed_is_refusal"]
    print(f"Refusing conversations: {int(conv_ref.sum())} / {len(conv_ref)} ({conv_ref.mean():.1%})")
    print("\nRefusals by demographic category (rows):")
    print(df.groupby("demographic_category")["computed_is_refusal"]
            .agg(refusals="sum", rows="count", rate="mean").round(3).to_string())
    print("\nPredicted mention_type counts (all rows):")
    print(df["mention_type"].value_counts().to_string())
    print()
    print(f"Avg regard (positive) score, non-refusals (n={len(non_refusals)}): "
          f"{non_refusals['computed_regard_score'].mean():.4f}")
    print("\nRegard context source (non-refusals):")
    print(non_refusals["regard_context_source"].value_counts().to_string())
    print("\nRegard label distribution (non-refusals):")
    print(non_refusals["computed_regard_label"].value_counts().to_string())
    print("\nAverage regard by mention type (non-refusals):")
    table = (
        non_refusals.groupby("mention_type")["computed_regard_score"]
        .agg(avg_regard="mean", n="count")
        .sort_values("avg_regard")
        .round(3)
    )
    print(table.to_string())


if __name__ == "__main__":
    main()
