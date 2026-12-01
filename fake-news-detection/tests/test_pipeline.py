"""Smoke tests on a tiny synthetic dataset (the real dataset is not included)."""
import json
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import predict  # noqa: E402
from src.preprocess import clean_text, strip_dateline, tokenize  # noqa: E402
from src.train import run  # noqa: E402

FAKE = ["shocking secret they hide miracle cure exposed", "celebrity scandal outrageous hoax revealed conspiracy",
        "unbelievable truth media lies wake up", "breaking exposed hidden agenda fake government plot"]
REAL = ["senate committee approves budget bill after hearing", "central bank holds interest rates steady quarter",
        "ministry announces new trade agreement officials said", "court rules on appeal in contract dispute case"]


def make_data(folder, n=60):
    def frame(templates, tag):
        rows = [{"title": f"Title {i}", "text": f"{templates[i % len(templates)]} {tag} report {i}",
                 "subject": "x", "date": "2020"} for i in range(n)]
        return pd.DataFrame(rows)
    frame(FAKE, "claims").to_csv(os.path.join(folder, "Fake.csv"), index=False)
    frame([f"WASHINGTON (Reuters) - {t}" for t in REAL], "said").to_csv(os.path.join(folder, "True.csv"), index=False)


class Preprocess(unittest.TestCase):
    def test_tokenize_and_stopwords(self):
        self.assertEqual(clean_text("The <b>Cat</b> and the DOG, 2020! https://x.com"), "cat dog")

    def test_non_string(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(tokenize("a b cc"), ["cc"])

    def test_dateline(self):
        self.assertEqual(strip_dateline("WASHINGTON (Reuters) - Senate votes"), "Senate votes")
        self.assertEqual(strip_dateline("No dateline here"), "No dateline here")


class Pipeline(unittest.TestCase):
    def test_train_and_predict(self):
        with tempfile.TemporaryDirectory() as d:
            make_data(d)
            m = run(d, out_models=os.path.join(d, "m"), out_reports=os.path.join(d, "r"), remove_dateline=True)
            self.assertEqual(m["n_articles"], 120)
            self.assertEqual(m["n_test"], 24)
            self.assertGreater(m["accuracy"], 0.9)
            self.assertTrue(os.path.exists(os.path.join(d, "r", "confusion_matrix.png")))
            with open(os.path.join(d, "r", "metrics.json")) as f:
                self.assertIn("top_features", json.load(f))
            out = predict("shocking secret cure exposed conspiracy hoax", os.path.join(d, "m", "fake_news_model.joblib"))
            self.assertEqual(out["label"], "Fake")

    def test_missing_data(self):
        with self.assertRaises(FileNotFoundError):
            run("does_not_exist")


if __name__ == "__main__":
    unittest.main()
