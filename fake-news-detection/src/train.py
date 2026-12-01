"""Train and evaluate the TF-IDF + Logistic Regression fake news classifier.

Usage:
    python -m src.train --data-dir data
    python -m src.train --data-dir data --remove-dateline --dedupe   # stricter evaluation
"""
import argparse
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from .data import LABELS, load_dataset  # noqa: E402


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def top_features(model: Pipeline, n: int = 15) -> dict:
    """Words that push a prediction most strongly toward Fake / Genuine."""
    names = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coefs = model.named_steps["clf"].coef_[0]
    order = np.argsort(coefs)
    return {"fake": names[order[-n:]][::-1].tolist(), "genuine": names[order[:n]].tolist()}


def run(data_dir, out_models="models", out_reports="reports", test_size=0.2, seed=42,
        remove_dateline=False, dedupe=False):
    os.makedirs(out_models, exist_ok=True)
    os.makedirs(out_reports, exist_ok=True)

    df = load_dataset(data_dir, remove_dateline=remove_dateline, dedupe=dedupe)
    print(f"Articles: {len(df):,}  (fake={int(df.label.sum()):,}, genuine={int((df.label == 0).sum()):,})")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=test_size, random_state=seed, stratify=df["label"]
    )
    # TF-IDF is fitted inside the pipeline on the training split only (no leakage).
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)

    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "n_articles": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_fake": round(precision_score(y_test, pred), 4),
        "recall_fake": round(recall_score(y_test, pred), 4),
        "f1_fake": round(f1_score(y_test, pred), 4),
        "f1_weighted": round(f1_score(y_test, pred, average="weighted"), 4),
        "confusion_matrix": {
            "true_genuine_pred_genuine": int(tn),
            "false_positives (genuine flagged fake)": int(fp),
            "false_negatives (fake passed as genuine)": int(fn),
            "true_fake_pred_fake": int(tp),
        },
        "options": {"remove_dateline": remove_dateline, "dedupe": dedupe, "seed": seed, "test_size": test_size},
    }

    print(classification_report(y_test, pred, target_names=[LABELS[0], LABELS[1]], digits=4))
    print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

    with open(os.path.join(out_reports, "metrics.json"), "w") as f:
        json.dump({**metrics, "top_features": top_features(model)}, f, indent=2)

    disp = ConfusionMatrixDisplay(cm, display_labels=[LABELS[0], LABELS[1]])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_reports, "confusion_matrix.png"), dpi=150)
    plt.close()

    joblib.dump(model, os.path.join(out_models, "fake_news_model.joblib"))
    print(f"Saved model to {out_models}/ and reports to {out_reports}/")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--remove-dateline", action="store_true", help="strip '(Reuters)' datelines before training")
    p.add_argument("--dedupe", action="store_true", help="drop duplicate articles before splitting")
    a = p.parse_args()
    run(a.data_dir, test_size=a.test_size, seed=a.seed, remove_dateline=a.remove_dateline, dedupe=a.dedupe)
