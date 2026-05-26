"""
Generate all thesis visualizations from saved model checkpoint.
Run after training to produce plots for the research paper.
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
    plot_confusion_matrix,
    plot_class_distribution,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Plots] Device: {device}")

    # Load & preprocess
    df = pd.read_csv(config.dataset_path)
    df = preprocess_dataframe(df, config.label_map)

    _, val_df = train_test_split(
        df, test_size=config.test_size,
        stratify=df['Sentiment'], random_state=config.random_state,
    )
    val_df = val_df.reset_index(drop=True)

    tokenizer = load_tokenizer(config.model_name)
    _, val_dl = create_dataloaders(
        val_df, val_df, tokenizer,
        max_length=config.max_length,
        batch_size_train=config.batch_size_train,
        batch_size_val=config.batch_size_val,
    )

    # Load best model
    model = load_model(config.model_name, config.num_labels)
    model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
    model.to(device)
    print("[Plots] Loaded best checkpoint.")

    # Evaluate
    y_pred, y_true = evaluate_model(model, val_dl, device)
    metrics = compute_metrics(y_true, y_pred)

    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # ── Confusion Matrix ──────────────────────────────────────────
    plot_confusion_matrix(y_true, y_pred, config.target_names, config.output_dir)

    # ── Class Distribution ────────────────────────────────────────
    plot_class_distribution(df, config.target_names, config.output_dir)

    # ── Per-class accuracy bar chart ──────────────────────────────
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    plt.figure(figsize=(8, 5))
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    bars = plt.bar(config.target_names, per_class_acc, color=colors, edgecolor='black', linewidth=0.5)
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{acc:.2%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Sentiment Class', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, 'per_class_accuracy.png'), dpi=150)
    plt.close()
    print("[Plots] Per-class accuracy plot saved.")

    # ── Precision / Recall / F1 comparison bar chart ──────────────
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None)

    x = np.arange(len(config.target_names))
    width = 0.25
    plt.figure(figsize=(10, 6))
    plt.bar(x - width, prec, width, label='Precision', color='#3498db', edgecolor='black', linewidth=0.5)
    plt.bar(x, rec, width, label='Recall', color='#2ecc71', edgecolor='black', linewidth=0.5)
    plt.bar(x + width, f1, width, label='F1-Score', color='#e74c3c', edgecolor='black', linewidth=0.5)
    plt.xlabel('Sentiment Class', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Precision, Recall, and F1-Score per Class', fontsize=14, fontweight='bold')
    plt.xticks(x, config.target_names)
    plt.legend(fontsize=11)
    plt.ylim(0, 1.1)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, 'precision_recall_f1.png'), dpi=150)
    plt.close()
    print("[Plots] Precision/Recall/F1 bar chart saved.")

    print("\n[Plots] All visualizations generated successfully!")


if __name__ == "__main__":
    main()
