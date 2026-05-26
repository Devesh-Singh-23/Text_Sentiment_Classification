"""
evaluate.py — Standalone evaluation script.
Loads the best checkpoint and evaluates on the validation set.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from preprocessing.cleaner import preprocess_dataframe
from models.roberta_model import load_tokenizer, load_model, create_dataloaders
from evaluation.evaluator import (
    evaluate_model,
    compute_metrics,
    print_classification_report,
    generate_all_plots,
)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def main():
    config = Config()
    set_seed(config.random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluate] Device: {device}")

    # Load & preprocess dataset (same split for reproducibility)
    df = pd.read_csv(config.dataset_path)
    df = preprocess_dataframe(df, config.label_map)

    _, val_df = train_test_split(
        df,
        test_size=config.test_size,
        stratify=df['Sentiment'],
        random_state=config.random_state,
    )
    val_df = val_df.reset_index(drop=True)

    tokenizer = load_tokenizer(config.model_name)
    _, val_dl = create_dataloaders(
        val_df, val_df, tokenizer,  # train_df unused but needed for API
        max_length=config.max_length,
        batch_size_train=config.batch_size_train,
        batch_size_val=config.batch_size_val,
    )

    # Load best model
    model = load_model(config.model_name, config.num_labels)
    if os.path.exists(config.checkpoint_path):
        model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
        print(f"[Evaluate] Loaded checkpoint: {config.checkpoint_path}")
    else:
        print(f"[Evaluate] WARNING: No checkpoint found at {config.checkpoint_path}")
        print("[Evaluate] Using base model weights.")

    model.to(device)

    y_pred, y_true = evaluate_model(model, val_dl, device)

    metrics = compute_metrics(y_true, y_pred)
    print("\nFINAL METRICS:")
    for name, value in metrics.items():
        print(f"  {name:>15s}: {value:.4f}")

    print_classification_report(y_true, y_pred, config.target_names, config.output_dir)


if __name__ == "__main__":
    main()
