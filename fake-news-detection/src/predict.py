"""Classify a news article with the trained model.

Usage:
    python -m src.predict "Article text here"
    python -m src.predict --file article.txt
"""
import argparse

import joblib

from .data import LABELS
from .preprocess import clean_text


def predict(text: str, model_path: str = "models/fake_news_model.joblib", remove_dateline: bool = False) -> dict:
    model = joblib.load(model_path)
    cleaned = clean_text(text, remove_dateline)
    if not cleaned:
        raise ValueError("The text has no usable words after cleaning.")
    proba_fake = float(model.predict_proba([cleaned])[0][1])
    label = int(proba_fake >= 0.5)
    return {
        "label": LABELS[label],
        "confidence": round(proba_fake if label else 1 - proba_fake, 4),
        "probability_fake": round(proba_fake, 4),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", help="article text")
    p.add_argument("--file", help="path to a text file")
    p.add_argument("--model", default="models/fake_news_model.joblib")
    p.add_argument("--remove-dateline", action="store_true", help="use if the model was trained with this flag")
    a = p.parse_args()
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            content = f.read()
    elif a.text:
        content = a.text
    else:
        p.error("Provide article text or --file")
    out = predict(content, a.model, a.remove_dateline)
    print(f"{out['label']}  (confidence {out['confidence']:.1%}, P(fake)={out['probability_fake']:.3f})")
