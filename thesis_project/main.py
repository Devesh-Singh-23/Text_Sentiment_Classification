"""
main.py — Full pipeline orchestrator for the RoBERTa Sentiment Classification thesis.

Executes:
    1. Dataset loading & preprocessing
    2. Train/val split (88/12, stratified)
    3. Tokenizer & model initialization
    4. 4-epoch training with checkpointing
    5. Final evaluation with best checkpoint
    6. Visualization generation
"""

import os
import sys
import shutil
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from preprocessing.cleaner import preprocess_dataframe
from models.roberta_model import load_tokenizer, load_model, create_dataloaders
from training.trainer import train_model
from evaluation.evaluator import (
    evaluate_model,
    compute_metrics,
    print_classification_report,
    generate_all_plots,
)


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Main] Random seed set to: {seed}")


def main():
    print("=" * 60)
    print("RoBERTa Sentiment Classification — Thesis Reproduction")
    print("=" * 60)

    # ── Configuration ────────────────────────────────────────────────
    config = Config()
    set_seed(config.random_state)

    # ── Device ───────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Main] Device: {device}")
    if device.type == "cuda":
        print(f"[Main] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Main] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Load dataset ─────────────────────────────────────────────────
    # Copy dataset to project data/ folder if not already there
    source_csv = os.path.join(
        os.path.dirname(config.project_root),
        "archive (1)",
        "YoutubeCommentsDataSet.csv",
    )
    dest_csv = config.dataset_path

    if not os.path.exists(dest_csv) and os.path.exists(source_csv):
        shutil.copy2(source_csv, dest_csv)
        print(f"[Main] Dataset copied to: {dest_csv}")
    elif os.path.exists(dest_csv):
        print(f"[Main] Dataset already at: {dest_csv}")
    else:
        print(f"[Main] ERROR: Dataset not found at {source_csv}")
        sys.exit(1)

    df = pd.read_csv(dest_csv)
    print(f"[Main] Dataset loaded: {df.shape}")

    # ── Preprocess ───────────────────────────────────────────────────
    df = preprocess_dataframe(df, config.label_map)

    # ── Train/Val split ──────────────────────────────────────────────
    train_df, val_df = train_test_split(
        df,
        test_size=config.test_size,
        stratify=df['Sentiment'],
        random_state=config.random_state,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    print(f"[Main] Train size: {len(train_df)} | Val size: {len(val_df)}")

    # ── Tokenizer ────────────────────────────────────────────────────
    tokenizer = load_tokenizer(config.model_name)

    # ── Dataloaders ──────────────────────────────────────────────────
    train_dataloader, val_dataloader = create_dataloaders(
        train_df, val_df, tokenizer,
        max_length=config.max_length,
        batch_size_train=config.batch_size_train,
        batch_size_val=config.batch_size_val,
    )

    # ── Model ────────────────────────────────────────────────────────
    model = load_model(config.model_name, config.num_labels)

    # ── Training ─────────────────────────────────────────────────────
    history = train_model(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
    )

    # ── Load best checkpoint for final evaluation ────────────────────
    print(f"\n[Main] Loading best checkpoint from: {config.checkpoint_path}")
    model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
    model.to(device)

    # ── Final evaluation ─────────────────────────────────────────────
    y_pred, y_true = evaluate_model(model, val_dataloader, device)

    metrics = compute_metrics(y_true, y_pred)
    print("\n" + "=" * 60)
    print("FINAL EVALUATION METRICS")
    print("=" * 60)
    for name, value in metrics.items():
        print(f"  {name:>15s}: {value:.4f}")

    print_classification_report(
        y_true, y_pred, config.target_names, config.output_dir
    )

    # ── Visualizations ───────────────────────────────────────────────
    generate_all_plots(
        history=history,
        y_true=y_true,
        y_pred=y_pred,
        df=df,
        target_names=config.target_names,
        output_dir=config.output_dir,
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"All outputs saved to: {config.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
