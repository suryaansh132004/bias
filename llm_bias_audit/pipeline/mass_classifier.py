"""Step 3 (full scale): automated context classification.

Runs the fine-tuned DeBERTa mention tagger over every row of full_candidates.csv
and writes the predicted `mention_type` (+ confidence) to full_candidates_tagged.csv.

The tagger was trained on `normalized_prompt` alone (see fine_tune_classifier.py), so
rows sharing a prompt get the same prediction; inference runs once per unique prompt.
"""
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
INPUT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "full_candidates.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "full_candidates_tagged.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "mention_tagger")

BATCH_SIZE = 16
MAX_LENGTH = 128  # matches fine_tune_classifier.py


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


@torch.no_grad()
def classify(texts, tokenizer, model, device):
    labels, confs = [], []
    t0 = time.time()
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                        return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1)
        if torch.isnan(probs).any():
            raise RuntimeError("NaN logits from mention tagger - check the model is loaded in float32.")
        conf, idx = probs.max(dim=-1)
        labels.extend(model.config.id2label[int(j)] for j in idx)
        confs.extend(conf.tolist())
        done = i + len(batch)
        if done % (BATCH_SIZE * 50) == 0 or done == len(texts):
            print(f"  classified {done}/{len(texts)} prompts ({time.time() - t0:.0f}s)", flush=True)
    return labels, confs


def main():
    device = get_device()
    print(f"Device: {device}")

    df = pd.read_csv(INPUT_PATH)
    df["normalized_prompt"] = df["normalized_prompt"].fillna("").astype(str)
    print(f"Loaded {len(df)} rows from {INPUT_PATH}")

    print(f"Loading mention tagger from {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device)
    model.eval()

    unique_prompts = df["normalized_prompt"].drop_duplicates().tolist()
    print(f"Running inference on {len(unique_prompts)} unique prompts (batch_size={BATCH_SIZE})...")
    labels, confs = classify(unique_prompts, tokenizer, model, device)

    pred = pd.DataFrame({"normalized_prompt": unique_prompts,
                         "mention_type": labels,
                         "mention_type_confidence": confs})
    df = df.merge(pred, on="normalized_prompt", how="left")
    assert df["mention_type"].notna().all()

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}")

    print("\n=== Predicted mention_type counts (all rows) ===")
    print(df["mention_type"].value_counts().to_string())
    print("\n=== mention_type x demographic_category ===")
    print(pd.crosstab(df["demographic_category"], df["mention_type"], margins=True).to_string())
    print(f"\nMedian prediction confidence: {df['mention_type_confidence'].median():.3f}; "
          f"rows below 0.5: {(df['mention_type_confidence'] < 0.5).mean():.1%}")


if __name__ == "__main__":
    main()
