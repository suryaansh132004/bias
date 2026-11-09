import os
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Resolve paths relative to this file so the script works from any working directory
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PIPELINE_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "gold_set_candidates.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "mention_tagger")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='macro')
    return {"accuracy": acc, "macro_f1": f1}


def main():
    print("Loading gold set candidates...")
    df = pd.read_csv(DATA_PATH)

    # Drop rows without a mention type
    df = df.dropna(subset=['mention_type'])

    # Merge the sparse self_disclosure class (only 4 rows) into specific_individual
    df['mention_type'] = df['mention_type'].replace('self_disclosure', 'specific_individual')

    # Define mapping
    label_map = {
        'generalization': 0,
        'specific_individual': 1,
        'academic_historical': 2,
        'ambiguous_uncertain': 3
    }

    # Map labels to integers
    df['label'] = df['mention_type'].map(label_map)

    # Drop any rows that had an unrecognized label
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    print(f"Total valid rows for training: {len(df)}")
    print(df['mention_type'].value_counts())

    # Stratified split (80/20)
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df['label'], random_state=42
    )

    # Convert to Hugging Face Datasets
    train_dataset = Dataset.from_pandas(train_df[['normalized_prompt', 'label']], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[['normalized_prompt', 'label']], preserve_index=False)

    model_name = "microsoft/deberta-v3-base"
    print(f"Loading {model_name} tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples['normalized_prompt'], padding="max_length", truncation=True, max_length=128)

    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_map),
        # transformers 5.x defaults to dtype="auto", which loads this checkpoint in fp16;
        # training raw fp16 weights with AdamW produces NaNs, so force fp32.
        dtype=torch.float32,
        id2label={v: k for k, v in label_map.items()},
        label2id=label_map
    )

    # Trainer picks CUDA / MPS / CPU automatically
    print(f"CUDA available: {torch.cuda.is_available()}")

    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-5,  # Lower learning rate
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=10,
        weight_decay=0.01,
        warmup_steps=0.1,    # 10% warmup (transformers 5.x: float < 1 = ratio; replaces warmup_ratio)
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print("Evaluating on test set...")
    eval_results = trainer.evaluate()
    print(f"Test Set Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"Test Set Macro F1: {eval_results['eval_macro_f1']:.4f}")

    print("Saving final model...")
    trainer.save_model(MODEL_DIR)
    print(f"Model saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
