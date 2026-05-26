"""
Model definitions, dataset class, and dataloader factory.
Uses cardiffnlp/twitter-roberta-base-sentiment as specified in the thesis.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd


class SentimentDataset(Dataset):
    """
    Custom PyTorch Dataset for sentiment classification.

    Returns:
        dict with 'input_ids', 'attention_mask', 'labels'
    """

    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts.tolist() if isinstance(texts, pd.Series) else texts
        self.labels = labels.tolist() if isinstance(labels, pd.Series) else labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long),
        }


def load_tokenizer(model_name: str):
    """Load the RoBERTa tokenizer."""
    print(f"[Model] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def load_model(model_name: str, num_labels: int):
    """Load the pre-trained RoBERTa model for sequence classification."""
    print(f"[Model] Loading model: {model_name} (num_labels={num_labels})")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
    return model


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tokenizer,
    max_length: int = 256,
    batch_size_train: int = 16,
    batch_size_val: int = 32,
):
    """
    Create training and validation DataLoaders.

    Args:
        train_df: Training DataFrame with 'Comment' and 'label' columns.
        val_df: Validation DataFrame with 'Comment' and 'label' columns.
        tokenizer: HuggingFace tokenizer.
        max_length: Max sequence length.
        batch_size_train: Training batch size.
        batch_size_val: Validation batch size.

    Returns:
        (train_dataloader, val_dataloader)
    """
    train_dataset = SentimentDataset(
        texts=train_df['Comment'],
        labels=train_df['label'],
        tokenizer=tokenizer,
        max_length=max_length,
    )

    val_dataset = SentimentDataset(
        texts=val_df['Comment'],
        labels=val_df['label'],
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=False,
    )

    print(f"[Model] Train DataLoader: {len(train_dataloader)} batches (batch_size={batch_size_train})")
    print(f"[Model] Val DataLoader:   {len(val_dataloader)} batches (batch_size={batch_size_val})")

    return train_dataloader, val_dataloader
