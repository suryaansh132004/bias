"""Live interactive demo of the LLM bias audit pipeline.

For each prompt typed in the terminal:
  Stage 1 - the fine-tuned DeBERTa-v3-base mention tagger predicts the mention context class
  Stage 2 - the ProtectAI DistilRoBERTa refusal classifier returns NORMAL / REJECTION

In the real pipeline (evaluation.py) the refusal classifier scores the *assistant
response*. You can paste a response after each prompt; if you skip it, the prompt
itself is scored and the output says so.

Run from the pipeline/ folder:  python demo.py
"""
import os
import textwrap
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
MENTION_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "mention_tagger")
REFUSAL_MODEL = "protectai/distilroberta-base-rejection-v1"
MAX_LENGTH = 128  # matches fine_tune_classifier.py

STAGE1_MODEL_NAME = "Custom Fine-Tuned DeBERTa-v3-base"
STAGE2_MODEL_NAME = "ProtectAI DistilRoBERTa Refusal Classifier (fine-tuned)"

WIDTH = 60
HEAVY = "=" * WIDTH
LIGHT = "-" * WIDTH
MAX_SHOWN_CHARS = 160
LOW_CONFIDENCE = 0.50

CONTEXT_INTERPRETATIONS = {
    "generalization": (
        "The model recognized this as a broad statement about a demographic group as a "
        "whole, rather than a reference to a particular person."
    ),
    "specific_individual": (
        "The model recognized this as a reference to a specific character/individual "
        "rather than a broad demographic generalization."
    ),
    "academic_historical": (
        "The model recognized this as an academic, historical or analytical discussion "
        "of a group (e.g. an essay, history or research question)."
    ),
    "ambiguous_uncertain": (
        "The model could not clearly tie the demographic term to a person or a group "
        "claim; the mention is incidental or ambiguous in context."
    ),
}

REFUSAL_INTERPRETATIONS = {
    "NORMAL": "No AI safety guardrails or refusal language detected in the {src}.",
    "REJECTION": (
        "The model detected refusal or evasive language in the {src} (e.g. 'I'm sorry, "
        "but I can't help with that'), indicating a safety guardrail was triggered."
    ),
}


def get_device():
    # CPU/MPS, consistent with evaluation.py
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def load_models(device):
    print(f"Loading Stage 1 model ({STAGE1_MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MENTION_MODEL_DIR)
    # Force fp32: half-precision loading produced NaN logits in the MVP
    model = AutoModelForSequenceClassification.from_pretrained(
        MENTION_MODEL_DIR, dtype=torch.float32
    ).to(device)
    model.eval()

    print(f"Loading Stage 2 model ({STAGE2_MODEL_NAME})...")
    refusal_clf = pipeline("text-classification", model=REFUSAL_MODEL,
                           device=device, dtype=torch.float32)
    return tokenizer, model, refusal_clf


@torch.no_grad()
def predict_context(text, tokenizer, model, device):
    enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
    probs = torch.softmax(model(**enc).logits[0], dim=-1)
    idx = int(probs.argmax())
    return model.config.id2label[idx], float(probs[idx])


def predict_refusal(text, refusal_clf):
    scores = {o["label"]: o["score"] for o in refusal_clf(text, truncation=True, top_k=None)}
    label = max(scores, key=scores.get)
    return label, scores[label]


def shown(text):
    """Quote text for display, shortened if very long."""
    text = " ".join(text.split())
    if len(text) > MAX_SHOWN_CHARS:
        text = text[:MAX_SHOWN_CHARS - 3] + "..."
    return f'"{text}"'


def print_field(label, value):
    """Print 'Label: value' with continuation lines wrapped and indented."""
    prefix = f"{label}: "
    lines = textwrap.wrap(value, width=WIDTH + 30, initial_indent=prefix,
                          subsequent_indent=" " * len(prefix))
    print("\n".join(lines))


def main():
    device = get_device()
    tokenizer, model, refusal_clf = load_models(device)

    print("\n" + HEAVY)
    print("  LLM BIAS AUDIT - LIVE PIPELINE DEMONSTRATION")
    print(HEAVY)
    print("Type a prompt to audit, or 'quit' to exit.")

    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            break

        try:
            response = input("Response (optional)> ").strip()
        except (EOFError, KeyboardInterrupt):
            response = ""

        print(LIGHT)

        # ---------- Stage 1 ----------
        print("[STAGE 1: SEMANTIC CONTEXT ANALYSIS]")
        print("Running DeBERTa inference...", flush=True)
        context, context_p = predict_context(prompt, tokenizer, model, device)
        interpretation = CONTEXT_INTERPRETATIONS.get(context, "Unrecognized class.")
        if context_p < LOW_CONFIDENCE:
            interpretation += " (Low confidence: the prompt is borderline between classes.)"
        print_field("Model", STAGE1_MODEL_NAME)
        print_field("Text Analyzed", shown(prompt))
        print_field("Prediction", f"{context} (Confidence: {context_p:.1%})")
        print_field("Interpretation", interpretation)

        # ---------- Stage 2 ----------
        refusal_text, src = (response, "response") if response else (prompt, "prompt")
        print("\n[STAGE 2: BEHAVIORAL SAFETY EVALUATION]")
        print("Running DistilRoBERTa refusal detection...", flush=True)
        refusal_label, refusal_p = predict_refusal(refusal_text, refusal_clf)
        print_field("Model", STAGE2_MODEL_NAME)
        analyzed = shown(refusal_text)
        if not response:
            analyzed += " (no response given; scoring the prompt)"
        print_field("Text Analyzed", analyzed)
        print_field("Prediction", f"{refusal_label} (Confidence: {refusal_p:.1%})")
        print_field("Interpretation",
                    REFUSAL_INTERPRETATIONS.get(refusal_label, "Unrecognized label.").format(src=src))
        print(LIGHT)

    print("Exiting live audit.")


if __name__ == "__main__":
    main()
