"""Load the processed dataset and its fixed train / val / test splits."""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path("data/processed")


def load_splits(path=DEFAULT_PATH):
    """Return {"train": df, "val": df, "test": df} with `text` (already cleaned) and `label`."""
    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(Path(path) / f"{name}.csv", usecols=["text_clean", "label"])
        splits[name] = df.rename(columns={"text_clean": "text"})
    return splits
