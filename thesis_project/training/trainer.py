"""
Training loop with balanced class weights, label smoothing,
gradient clipping, warmup scheduler, and best-model checkpointing.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
from tqdm import tqdm


def compute_balanced_weights(labels, num_classes: int, device):
    """
    Compute balanced class weights using sklearn and return as a tensor.
    """
    classes = np.arange(num_classes)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=np.array(labels),
    )
    weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"[Training] Balanced class weights: {class_weights}")
    return weights


def train_model(
    model,
    train_dataloader,
    val_dataloader,
    config,
    device,
):
    """
    Full training loop following the thesis methodology.

    Args:
        model: RoBERTa model.
        train_dataloader: Training DataLoader.
        val_dataloader: Validation DataLoader.
        config: Config dataclass with all hyperparameters.
        device: torch.device.

    Returns:
        history: dict with training/validation metrics per epoch.
    """
    model.to(device)

    # ── Balanced class weights ───────────────────────────────────────
    train_labels = []
    for batch in train_dataloader:
        train_labels.extend(batch['labels'].tolist())

    class_weights = compute_balanced_weights(train_labels, config.num_labels, device)

    # ── Loss function with label smoothing ───────────────────────────
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.label_smoothing,
    )

    # ── Optimizer ────────────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
    )

    # ── Scheduler ────────────────────────────────────────────────────
    total_steps = len(train_dataloader) * config.epochs
    num_warmup_steps = int(config.warmup_ratio * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"[Training] Total steps: {total_steps}")
    print(f"[Training] Warmup steps: {num_warmup_steps}")
    print(f"[Training] Epochs: {config.epochs}")

    # ── Training history ─────────────────────────────────────────────
    history = {
        'train_loss': [],
        'val_accuracy': [],
        'val_weighted_f1': [],
        'val_macro_f1': [],
    }

    best_weighted_f1 = 0.0

    # ── Training loop ────────────────────────────────────────────────
    for epoch in range(config.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config.epochs}")
        print(f"{'='*60}")

        # ── Train phase ──────────────────────────────────────────────
        model.train()
        total_train_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            train_dataloader,
            desc=f"Training Epoch {epoch + 1}",
            unit="batch",
        )

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits

            # Compute loss
            loss = criterion(logits, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.max_grad_norm,
            )

            # Optimizer step
            optimizer.step()

            # Scheduler step
            scheduler.step()

            total_train_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}',
            })

        avg_train_loss = total_train_loss / num_batches
        history['train_loss'].append(avg_train_loss)
        print(f"\n[Training] Epoch {epoch + 1} — Avg Training Loss: {avg_train_loss:.4f}")

        # ── Validation phase ─────────────────────────────────────────
        val_accuracy, val_weighted_f1, val_macro_f1 = validate(
            model, val_dataloader, device
        )

        history['val_accuracy'].append(val_accuracy)
        history['val_weighted_f1'].append(val_weighted_f1)
        history['val_macro_f1'].append(val_macro_f1)

        print(f"[Validation] Accuracy:    {val_accuracy:.4f}")
        print(f"[Validation] Weighted F1: {val_weighted_f1:.4f}")
        print(f"[Validation] Macro F1:    {val_macro_f1:.4f}")

        # ── Checkpointing ────────────────────────────────────────────
        if val_weighted_f1 > best_weighted_f1:
            best_weighted_f1 = val_weighted_f1
            torch.save(model.state_dict(), config.checkpoint_path)
            print(f"[Checkpoint] New best model saved! Weighted F1: {val_weighted_f1:.4f}")
            print(f"[Checkpoint] Saved to: {config.checkpoint_path}")

    print(f"\n{'='*60}")
    print(f"Training Complete! Best Weighted F1: {best_weighted_f1:.4f}")
    print(f"{'='*60}")

    return history


def validate(model, val_dataloader, device):
    """
    Run validation and return accuracy, weighted F1, and macro F1.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validating", unit="batch"):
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

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    macro_f1 = f1_score(all_labels, all_preds, average='macro')

    return accuracy, weighted_f1, macro_f1
