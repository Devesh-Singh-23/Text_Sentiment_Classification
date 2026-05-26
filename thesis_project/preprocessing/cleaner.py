"""
Text preprocessing pipeline for social-media text.
Implements the exact 8-step cleaning pipeline from the thesis.
"""

import re
import pandas as pd


def clean_text(text: str) -> str:
    """
    Clean a single text string using the thesis preprocessing pipeline.

    Steps:
        1. Convert to string
        2. Lowercase
        3. Remove URLs
        4. Remove @mentions
        5. Remove #hashtags
        6. Remove special characters (keep alphanumerics, whitespace, .,!?')
        7. Normalize whitespace
        8. Strip whitespace
    """
    # Step 1: Convert to string
    text = str(text)

    # Step 2: Lowercase
    text = text.lower()

    # Step 3: Remove URLs
    text = re.sub(r'http\S+|https\S+|www\.\S+', '', text)

    # Step 4: Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Step 5: Remove hashtags
    text = re.sub(r'#\w+', '', text)

    # Step 6: Remove special characters (keep letters, digits, whitespace, .,!?')
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", '', text)

    # Step 7: Normalize whitespace
    text = ' '.join(text.split())

    # Step 8: Strip whitespace
    text = text.strip()

    return text


def preprocess_dataframe(df: pd.DataFrame, label_map: dict) -> pd.DataFrame:
    """
    Apply full preprocessing pipeline to the dataframe.

    Args:
        df: DataFrame with 'Comment' and 'Sentiment' columns.
        label_map: Dict mapping sentiment strings to integer labels.

    Returns:
        Cleaned DataFrame with encoded labels.
    """
    print(f"[Preprocessing] Original dataset size: {len(df)}")

    # Drop rows with null comments
    df = df.dropna(subset=['Comment']).copy()
    print(f"[Preprocessing] After dropping nulls: {len(df)}")

    # Apply text cleaning
    df['Comment'] = df['Comment'].apply(clean_text)

    # Remove rows where cleaned text is empty
    df = df[df['Comment'].str.len() > 0].copy()
    print(f"[Preprocessing] After removing empty texts: {len(df)}")

    # Encode labels
    df['label'] = df['Sentiment'].map(label_map)
    print(f"[Preprocessing] Label distribution:\n{df['label'].value_counts().sort_index()}")

    return df
