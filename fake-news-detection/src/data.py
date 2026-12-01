"""Load the Fake and Real News dataset (Fake.csv + True.csv)."""
import os

import pandas as pd

from .preprocess import clean_text

LABELS = {0: "Genuine", 1: "Fake"}


def load_dataset(data_dir: str = "data", remove_dateline: bool = False, dedupe: bool = False):
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")
    for path in (fake_path, true_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Download the dataset and put Fake.csv and True.csv in '{data_dir}/'. "
                "See data/README.md."
            )

    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"], true["label"] = 1, 0  # 1 = Fake, 0 = Genuine
    df = pd.concat([fake, true], ignore_index=True)

    df["raw"] = df["title"].fillna("") + ". " + df["text"].fillna("")
    if dedupe:
        df = df.drop_duplicates(subset="raw").reset_index(drop=True)

    df["clean"] = df["raw"].map(lambda t: clean_text(t, remove_dateline))
    df = df[df["clean"].str.len() > 0].reset_index(drop=True)
    return df[["raw", "clean", "label"]]
