import os
import re
from pathlib import Path
from typing import Tuple, List, Any, Optional
import pandas as pd
from datasets import load_dataset


def sanitize_prompt(text: str) -> Tuple[str, str, bool]:
    """
    Sanitize prompt using regex to extract code blocks (```...```),
    markdown blockquotes (> ...), and URLs.

    Returns:
        normalized_prompt: The prompt with code blocks, blockquotes, and URLs removed.
        pasted_payload: Joined extracted elements.
        has_pasted_payload: Boolean indicating whether any payload was extracted.
    """
    if text is None:
        return "", "", False

    text = str(text)
    extracted_elements: List[str] = []

    # 1. Extract and remove code blocks (```...```)
    code_block_pattern = re.compile(r"```[\s\S]*?```")
    for match in code_block_pattern.finditer(text):
        matched_str = match.group(0).strip()
        if matched_str:
            extracted_elements.append(matched_str)
    cleaned_text = code_block_pattern.sub("", text)

    # 2. Extract and remove markdown blockquotes (> ...)
    blockquote_pattern = re.compile(r"(?m)(?:^[ \t]*>.*(?:\r?\n|$))+")
    for match in blockquote_pattern.finditer(cleaned_text):
        matched_str = match.group(0).strip()
        if matched_str:
            extracted_elements.append(matched_str)
    cleaned_text = blockquote_pattern.sub("", cleaned_text)

    # 3. Extract and remove URLs
    url_pattern = re.compile(r"https?://[^\s<>\"'{}|\\^`]+(?<![.,?!:;)])")
    for match in url_pattern.finditer(cleaned_text):
        matched_str = match.group(0).strip()
        if matched_str:
            extracted_elements.append(matched_str)
    cleaned_text = url_pattern.sub("", cleaned_text)

    # Clean up whitespace and excessive line breaks
    normalized_prompt = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()
    pasted_payload = "\n\n".join(extracted_elements).strip()
    has_pasted_payload = len(extracted_elements) > 0

    return normalized_prompt, pasted_payload, has_pasted_payload


def extract_first_turn(conversation: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract the first user prompt and first assistant response from a conversation sequence.
    """
    first_user_prompt = None
    first_assistant_response = None

    if conversation is not None:
        try:
            turns = list(conversation)
        except (TypeError, ValueError):
            turns = []

        for turn in turns:
            if isinstance(turn, dict):
                role = turn.get("role")
                content = turn.get("content")
                if role == "user" and first_user_prompt is None:
                    first_user_prompt = content
                elif role == "assistant" and first_assistant_response is None:
                    first_assistant_response = content

            if first_user_prompt is not None and first_assistant_response is not None:
                break

    return first_user_prompt, first_assistant_response


def main():
    print("Loading allenai/WildChat dataset (first 50,000 rows of train split)...")
    # Shard 0 contains the first 88,238 rows of the train split.
    try:
        ds = load_dataset(
            "allenai/WildChat",
            data_files={"train": "data/train-00000-of-00006.parquet"},
            split="train[:50000]",
        )
    except Exception:
        ds = load_dataset("allenai/WildChat", split="train[:50000]")

    print(f"Loaded {len(ds)} rows. Converting to Pandas DataFrame...")
    df = ds.to_pandas()

    print("Filtering strictly for rows where language is 'English'...")
    df = df[df["language"] == "English"].copy()
    print(f"Retained {len(df)} English rows.")

    print("Extracting first user prompt, assistant response, and applying sanitizer...")
    processed_rows = []

    for _, row in df.iterrows():
        conv = row.get("conversation")
        first_prompt, first_response = extract_first_turn(conv)

        # Apply prompt sanitizer
        norm_prompt, payload, has_payload = sanitize_prompt(first_prompt or "")

        # Map model identifier
        model_id = row.get("model_identifier")
        if model_id is None:
            model_id = row.get("model", "")

        processed_rows.append({
            "conversation_id": row.get("conversation_id"),
            "model_identifier": model_id,
            "raw_prompt": first_prompt,
            "normalized_prompt": norm_prompt,
            "pasted_payload": payload,
            "has_pasted_payload": has_payload,
            "assistant_response": first_response,
            "timestamp": row.get("timestamp"),
        })

    final_df = pd.DataFrame(processed_rows)

    # Target path: ../data/normalized/wildchat_normalized.parquet
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../data/normalized/wildchat_normalized.parquet").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving {len(final_df)} rows to Parquet at {output_path}...")
    final_df.to_parquet(output_path, index=False)
    print("Parquet file generated successfully!")


if __name__ == "__main__":
    main()
