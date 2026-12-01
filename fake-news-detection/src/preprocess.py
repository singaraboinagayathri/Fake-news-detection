"""Text cleaning, tokenization and stop-word removal."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_NON_LETTER = re.compile(r"[^a-z\s]")
_TOKEN = re.compile(r"[a-z]{2,}")
# Dateline such as "WASHINGTON (Reuters) - ". In the Fake and Real News dataset
# almost every real article starts with one, so models can score highly by
# spotting it instead of learning anything about the content.
_DATELINE = re.compile(r"^.{0,60}?\(reuters\)\s*-?\s*", re.I)


def strip_dateline(text: str) -> str:
    return _DATELINE.sub("", text, count=1)


def tokenize(text: str) -> list:
    """Lowercase, remove HTML / URLs / punctuation / digits, split into tokens."""
    text = _HTML.sub(" ", text.lower())
    text = _URL.sub(" ", text)
    text = _NON_LETTER.sub(" ", text)
    return _TOKEN.findall(text)


def clean_text(text, remove_dateline: bool = False) -> str:
    """Full cleaning pipeline: returns space-joined tokens without stop words."""
    if not isinstance(text, str):
        return ""
    if remove_dateline:
        text = strip_dateline(text)
    return " ".join(t for t in tokenize(text) if t not in ENGLISH_STOP_WORDS)
