"""
Evaluation utilities: metrics computation, classification report,
confusion matrix, and training curve visualizations.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm


def evaluate_model(model, dataloader, device):
    """
    Run inference on a dataloader and collect predictions + true labels.

    Returns:
        (all_preds, all_labels) as numpy arrays.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", unit="batch"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


def compute_metrics(y_true, y_pred):
    """Compute all required evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
        'macro_f1': f1_score(y_true, y_pred, average='macro'),
    }
    return metrics


def print_classification_report(y_true, y_pred, target_names, output_dir=None):
    """Print and optionally save the classification report."""
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
    )
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)

    if output_dir:
        report_path = os.path.join(output_dir, "classification_report.txt")
        with open(report_path, 'w') as f:
            f.write("CLASSIFICATION REPORT\n")
            f.write("=" * 60 + "\n")
            f.write(report)
        print(f"[Evaluation] Report saved to: {report_path}")

    return report


def plot_confusion_matrix(y_true, y_pred, target_names, output_dir):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=target_names,
        yticklabels=target_names,
        linewidths=0.5,
        linecolor='gray',
    )
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluation] Confusion matrix saved to: {save_path}")


def plot_training_loss_curve(history, output_dir):
    """Plot and save the training loss curve."""
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], 'b-o', linewidth=2, markersize=8, label='Training Loss')
    plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "training_loss_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluation] Training loss curve saved to: {save_path}")


def plot_validation_accuracy_curve(history, output_dir):
    """Plot and save the validation accuracy curve."""
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history['val_accuracy']) + 1)
    plt.plot(epochs, history['val_accuracy'], 'g-o', linewidth=2, markersize=8, label='Validation Accuracy')
    plt.title('Validation Accuracy Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    plt.ylim(0, 1)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "validation_accuracy_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluation] Validation accuracy curve saved to: {save_path}")


def plot_f1_curve(history, output_dir):
    """Plot and save weighted F1 and macro F1 curves."""
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history['val_weighted_f1']) + 1)
    plt.plot(epochs, history['val_weighted_f1'], 'r-o', linewidth=2, markersize=8, label='Weighted F1')
    plt.plot(epochs, history['val_macro_f1'], 'm-s', linewidth=2, markersize=8, label='Macro F1')
    plt.title('F1 Score Curves', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    plt.ylim(0, 1)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "f1_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluation] F1 curve saved to: {save_path}")


def plot_class_distribution(df, target_names, output_dir):
    """Plot and save class distribution bar chart."""
    plt.figure(figsize=(8, 5))
    counts = df['label'].value_counts().sort_index()
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    bars = plt.bar(target_names, counts.values, color=colors, edgecolor='black', linewidth=0.5)

    # Add count labels on bars
    for bar, count in zip(bars, counts.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2.,
            bar.get_height() + 50,
            str(count),
            ha='center', va='bottom', fontsize=12, fontweight='bold',
        )

    plt.title('Class Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluation] Class distribution plot saved to: {save_path}")


def generate_all_plots(history, y_true, y_pred, df, target_names, output_dir):
    """Generate all thesis visualizations."""
    print("\n[Evaluation] Generating visualizations...")
    plot_confusion_matrix(y_true, y_pred, target_names, output_dir)
    plot_training_loss_curve(history, output_dir)
    plot_validation_accuracy_curve(history, output_dir)
    plot_f1_curve(history, output_dir)
    plot_class_distribution(df, target_names, output_dir)
    print("[Evaluation] All visualizations saved!")
