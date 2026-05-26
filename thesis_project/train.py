"""
train.py — Training-only entry point.
Loads data, preprocesses, splits, and trains the model.
"""

import os
import sys
import shutil
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from preprocessing.cleaner import preprocess_dataframe
from models.roberta_model import load_tokenizer, load_model, create_dataloaders
from training.trainer import train_model


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    config = Config()
    set_seed(config.random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    # Load dataset
    source_csv = os.path.join(
        os.path.dirname(config.project_root),
        "archive (1)",
        "YoutubeCommentsDataSet.csv",
    )
    if not os.path.exists(config.dataset_path) and os.path.exists(source_csv):
        shutil.copy2(source_csv, config.dataset_path)

    df = pd.read_csv(config.dataset_path)
    df = preprocess_dataframe(df, config.label_map)

    train_df, val_df = train_test_split(
        df,
        test_size=config.test_size,
        stratify=df['Sentiment'],
        random_state=config.random_state,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    tokenizer = load_tokenizer(config.model_name)
    train_dl, val_dl = create_dataloaders(
        train_df, val_df, tokenizer,
        max_length=config.max_length,
        batch_size_train=config.batch_size_train,
        batch_size_val=config.batch_size_val,
    )

    model = load_model(config.model_name, config.num_labels)

    history = train_model(model, train_dl, val_dl, config, device)
    print("[Train] Training complete.")


if __name__ == "__main__":
    main()
