"""
Centralized configuration for the RoBERTa Sentiment Classification project.
All hyperparameters from the thesis are defined here for reproducibility.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Config:
    """All thesis hyperparameters in one place."""

    # ── Model ────────────────────────────────────────────────────────────
    model_name: str = "cardiffnlp/twitter-roberta-base-sentiment"
    num_labels: int = 3

    # ── Tokenizer ────────────────────────────────────────────────────────
    max_length: int = 256
    truncation: bool = True
    padding: str = "max_length"

    # ── Dataset split ────────────────────────────────────────────────────
    test_size: float = 0.12
    random_state: int = 42

    # ── Dataloader ───────────────────────────────────────────────────────
    batch_size_train: int = 16
    batch_size_val: int = 32

    # ── Training ─────────────────────────────────────────────────────────
    epochs: int = 4
    learning_rate: float = 1.5e-5
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0

    # ── Loss ─────────────────────────────────────────────────────────────
    label_smoothing: float = 0.05

    # ── Label mapping ────────────────────────────────────────────────────
    label_map: Dict[str, int] = field(default_factory=lambda: {
        "negative": 0,
        "neutral": 1,
        "positive": 2,
    })
    target_names: List[str] = field(default_factory=lambda: [
        "negative", "neutral", "positive"
    ])

    # ── Paths ────────────────────────────────────────────────────────────
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = ""
    output_dir: str = ""
    checkpoint_path: str = ""

    def __post_init__(self):
        self.data_dir = os.path.join(self.project_root, "data")
        self.output_dir = os.path.join(self.project_root, "outputs")
        self.checkpoint_path = os.path.join(self.output_dir, "best_roberta.pt")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

    @property
    def dataset_path(self):
        return os.path.join(self.data_dir, "YoutubeCommentsDataSet.csv")
