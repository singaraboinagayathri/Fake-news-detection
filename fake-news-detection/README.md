# Fake News Detection using NLP and Machine Learning

An end-to-end binary text classification pipeline that labels news articles as **Fake** or **Genuine** from the article text alone. It uses TF-IDF features and a Logistic Regression classifier, a lightweight and interpretable baseline.

**Tech stack:** Python · Pandas · NumPy · Scikit-learn · NLP · TF-IDF · Logistic Regression

## Pipeline

```
Fake.csv + True.csv ─► title + text ─► cleaning ─► tokenization ─► stop-word removal
        ─► TF-IDF (1-2 grams, 50k features) ─► Logistic Regression ─► evaluation
```

| Step | What happens | Code |
|------|--------------|------|
| Load | Combine fake and real articles (44,898 rows), label Fake = 1, Genuine = 0 | `src/data.py` |
| Clean | Lowercase, strip HTML, URLs, punctuation and digits | `src/preprocess.py` |
| Tokenize | Regex tokenizer, words of 2+ letters | `src/preprocess.py` |
| Stop words | Remove scikit-learn's English stop-word list | `src/preprocess.py` |
| Features | `TfidfVectorizer` (unigrams + bigrams, sublinear TF, max 50,000 features) | `src/train.py` |
| Model | `LogisticRegression` | `src/train.py` |
| Evaluate | Stratified 80/20 split (`random_state=42`): accuracy, precision, recall, F1, confusion matrix | `src/train.py` |

TF-IDF is fitted inside a scikit-learn `Pipeline` on the training split only, so no test data leaks into the features.

## Project structure

```
.
├── data/                 # put Fake.csv and True.csv here (see data/README.md)
├── models/               # trained model is saved here
├── reports/              # metrics.json and confusion_matrix.png are written here
├── src/
│   ├── preprocess.py     # cleaning, tokenization, stop-word removal
│   ├── data.py           # dataset loading
│   ├── train.py          # training + evaluation
│   └── predict.py        # classify new text
├── tests/test_pipeline.py
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/singaraboinagayathri/Fake-news-detection.git
cd Fake-news-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the dataset into `data/` (see [data/README.md](data/README.md)).
2. Train and evaluate:
   ```bash
   python -m src.train --data-dir data
   ```
   This prints the classification report and confusion matrix, and saves `models/fake_news_model.joblib`, `reports/metrics.json` and `reports/confusion_matrix.png`.
3. Classify an article:
   ```bash
   python -m src.predict "Paste the article text here"
   python -m src.predict --file article.txt
   ```
4. Run the tests (they use a tiny synthetic dataset, not the real one):
   ```bash
   python -m unittest discover -s tests -v
   ```

## Results

Held-out test set: 20% of 44,898 articles (8,980 articles), stratified split, `random_state=42`.

| Metric | Score |
|--------|------:|
| Accuracy | `<fill in from reports/metrics.json>` |
| Precision (Fake) | `<fill in>` |
| Recall (Fake) | `<fill in>` |
| F1-score (Fake) | `<fill in>` |

| | Predicted Genuine | Predicted Fake |
|---|---:|---:|
| **Actual Genuine** | `<TN>` | `<FP>` (genuine flagged as fake) |
| **Actual Fake** | `<FN>` (fake passed as genuine) | `<TP>` |

After you run the training, copy your real numbers from `reports/metrics.json` into this table and add `reports/confusion_matrix.png` here with `![Confusion matrix](reports/confusion_matrix.png)`.

The model also reports the words that push predictions most strongly toward Fake or Genuine (`top_features` in `metrics.json`), which is the main benefit of using a linear model.

## Important note: why accuracy is so high on this dataset

Scores above 98% on this dataset are common, and part of that comes from the data itself rather than from "understanding" news:

- Most **real** articles begin with a dateline such as "WASHINGTON (Reuters) -", which the fake articles lack. A model can use it as a shortcut.
- The dataset contains **duplicate articles**, so some test articles also appear in the training set.

To measure performance more strictly, run:

```bash
python -m src.train --data-dir data --remove-dateline --dedupe
```

Expect lower scores in that setting. The model also learns the style and topics of this particular collection (mostly US politics, 2015–2018), so it will not generalize to other sources or time periods without retraining on more varied data.

## Limitations and future work

- A classifier on text alone cannot check facts; it detects patterns in writing, not truth.
- Try other models (Linear SVM, Naive Bayes, Random Forest) and compare them.
- Add cross-validation and hyperparameter tuning with `GridSearchCV`.
- Test on a second, different dataset to measure generalization.
- Add a simple web interface with Flask or Streamlit.

## Author

**Singaraboina Gayathri** · [@singaraboinagayathri](https://github.com/singaraboinagayathri)

## License

MIT. See [LICENSE](LICENSE).
