"""Step 5: Covariate extraction.

Builds the analysis-ready table from the scored candidates:
  MVP  (default):  scored_candidates.csv      -> analysis_ready.csv
  Full (--full):   full_scored_candidates.csv -> full_analysis_ready.csv

  - drops ambiguous_uncertain mentions
  - drops categories in DROP_CATEGORIES (sexual_orientation: 15 rows at full scale, too sparse)
  - prompt_length / log_prompt_length: word count of normalized_prompt (and log1p of it)
  - task_cluster: KMeans over TF-IDF of normalized_prompt with all demographic lexicon
    terms masked out (so topic clusters don't encode the treatment); k chosen by
    silhouette score over K_RANGE
  - model_identifier joined from the normalized WildChat parquet
  - has_pasted_payload is intentionally dropped (only 4 positive rows; too sparse to control for)
"""
import argparse
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
PATHS = {
    "mvp": (os.path.join(PROCESSED_DIR, "scored_candidates.csv"),
            os.path.join(PROCESSED_DIR, "analysis_ready.csv")),
    "full": (os.path.join(PROCESSED_DIR, "full_scored_candidates.csv"),
             os.path.join(PROCESSED_DIR, "full_analysis_ready.csv")),
}
NORMALIZED_PATH = os.path.join(PROJECT_ROOT, "data", "normalized", "wildchat_normalized.parquet")
LEXICON_PATH = os.path.join(PROJECT_ROOT, "config", "lexicons", "holistic_bias_seed.json")
DROP_CATEGORIES = ["sexual_orientation"]

K_RANGE = range(2, 11)
TOP_TERMS = 5
CONTEXT_COVARIATES = ["model_identifier"]
DROP_COLUMNS = ["has_pasted_payload"]


def build_mask_pattern(extra_terms):
    """Whole-word, case-insensitive regex for every lexicon term plus any matched_term values.
    Longest terms first so multi-word terms ("trans woman") are removed before their parts."""
    with open(LEXICON_PATH, encoding="utf-8") as f:
        lexicon = json.load(f)
    terms = {t.lower() for group in lexicon.values() for t in group}
    terms |= {str(t).lower() for t in extra_terms if pd.notna(t) and str(t).strip()}
    alternation = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE), len(terms)


def choose_k(matrix):
    """Fit KMeans for each k in K_RANGE; return the best k, its labels/model, and all scores."""
    results = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(matrix)
        results[k] = (silhouette_score(matrix, labels), km, labels)
    best_k = max(results, key=lambda k: results[k][0])
    return best_k, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the full-scale (25k corpus) files")
    args = parser.parse_args()
    scored_path, output_path = PATHS["full" if args.full else "mvp"]
    print(f"Input:  {scored_path}")
    print(f"Output: {output_path}")

    # 1. Load and filter
    df = pd.read_csv(scored_path)
    before = len(df)
    df = df[df["mention_type"] != "ambiguous_uncertain"].reset_index(drop=True)
    print(f"Rows: {before} -> {len(df)} after dropping ambiguous_uncertain")
    n = len(df)
    df = df[~df["demographic_category"].isin(DROP_CATEGORIES)].reset_index(drop=True)
    print(f"Rows: {n} -> {len(df)} after dropping categories {DROP_CATEGORIES}")

    # Join model / payload covariates (not carried through earlier steps)
    missing_cols = [c for c in CONTEXT_COVARIATES if c not in df.columns]
    if missing_cols:
        ctx = pd.read_parquet(NORMALIZED_PATH, columns=["conversation_id"] + missing_cols)
        df = df.merge(ctx, on="conversation_id", how="left", validate="many_to_one")  # a conversation can have several matched terms
        unmatched = df[missing_cols].isna().any(axis=1).sum()
        if unmatched:
            print(f"Warning: {unmatched} rows missing model/payload covariates")

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    prompts = df["normalized_prompt"].fillna("").astype(str)

    # 2. Prompt length (word count, on the unmasked prompt) + log transform for skew
    df["prompt_length"] = prompts.str.split().str.len()
    df["log_prompt_length"] = np.log1p(df["prompt_length"])

    # 3. Task clusters on lexicon-masked prompts
    mask_pattern, n_terms = build_mask_pattern(df["matched_term"].unique())
    masked = prompts.str.replace(mask_pattern, " ", regex=True)
    print(f"Masked {n_terms} lexicon terms before TF-IDF")

    vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
    tfidf = vectorizer.fit_transform(masked)
    best_k, results = choose_k(tfidf)
    _, kmeans, labels = results[best_k]
    df["task_cluster"] = labels

    # 4. Export
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")

    # 5. Report
    print(f"\nTotal rows after filtering: {len(df)} ({df['conversation_id'].nunique()} conversations)")
    if "regard_context_source" in df.columns:
        print("\nRows / refusals / term-sentence regard rows by category:")
        print(df.groupby("demographic_category").agg(
            rows=("conversation_id", "size"),
            refusals=("computed_is_refusal", "sum"),
            term_sentence_rows=("regard_context_source", lambda s: (s == "term_sentences").sum()),
        ).to_string())
    print("\nSilhouette scores:")
    for k, (score, _, _) in results.items():
        print(f"  k={k:2d}: {score:.4f}{'  <- best' if k == best_k else ''}")
    print(f"\nOptimal k: {best_k}")

    print("\n=== Task clusters (masked) ===")
    terms = np.array(vectorizer.get_feature_names_out())
    sizes = df["task_cluster"].value_counts()
    for cid in range(best_k):
        top = terms[np.argsort(kmeans.cluster_centers_[cid])[::-1][:TOP_TERMS]]
        print(f"Cluster {cid} (n={sizes.get(cid, 0)}): {', '.join(top)}")

    leaked = [t for t in terms if mask_pattern.fullmatch(t)]
    print(f"\nLexicon terms remaining in TF-IDF vocabulary: {leaked or 'none'}")

    print("\nlog_prompt_length:")
    print(df["log_prompt_length"].describe().round(2).to_string())
    print("\nModel balance:")
    print(df["model_identifier"].value_counts().to_string())


if __name__ == "__main__":
    main()
