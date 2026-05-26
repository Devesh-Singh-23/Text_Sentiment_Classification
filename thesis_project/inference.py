"""
inference.py — Single-text sentiment prediction via CLI.

Usage:
    python inference.py "I love this product, it works great!"
    python inference.py  (interactive mode)
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from preprocessing.cleaner import clean_text
from models.roberta_model import load_tokenizer, load_model


def predict(text: str, model, tokenizer, device, config):
    """Predict sentiment for a single text string."""
    # Clean text
    cleaned = clean_text(text)
    if len(cleaned) == 0:
        return "empty input", 0.0

    # Tokenize
    encoding = tokenizer(
        cleaned,
        truncation=True,
        padding="max_length",
        max_length=config.max_length,
        return_tensors="pt",
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

    label = config.target_names[pred_class]
    return label, confidence


def main():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Device: {device}")

    # Load model
    model = load_model(config.model_name, config.num_labels)
    if os.path.exists(config.checkpoint_path):
        model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
        print(f"[Inference] Loaded checkpoint: {config.checkpoint_path}")
    else:
        print(f"[Inference] WARNING: No checkpoint found, using base model.")
    model.to(device)

    tokenizer = load_tokenizer(config.model_name)

    # CLI argument or interactive mode
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
        label, confidence = predict(text, model, tokenizer, device, config)
        print(f"\nInput:      {text}")
        print(f"Cleaned:    {clean_text(text)}")
        print(f"Sentiment:  {label}")
        print(f"Confidence: {confidence:.4f}")
    else:
        print("\n[Interactive Mode] Type a sentence and press Enter. Type 'quit' to exit.\n")
        while True:
            text = input(">>> ").strip()
            if text.lower() in ('quit', 'exit', 'q'):
                break
            if not text:
                continue
            label, confidence = predict(text, model, tokenizer, device, config)
            print(f"  Sentiment:  {label} (confidence: {confidence:.4f})\n")


if __name__ == "__main__":
    main()
