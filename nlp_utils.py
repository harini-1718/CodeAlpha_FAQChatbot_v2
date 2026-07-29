"""
nlp_utils.py
------------
Text preprocessing utilities using NLTK.

Pipeline:
 1. Lowercase the text
 2. Remove punctuation / non-alphabetic characters
 3. Tokenize into words
 4. Remove stopwords (common words like "the", "is", "a")
 5. Lemmatize each token (reduce to base/dictionary form)

The cleaned, lemmatized text is later converted into TF-IDF vectors
for similarity matching in chatbot.py.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_data():
    """
    Downloads the NLTK resources needed for tokenization, stopwords,
    and lemmatization. Safe to call multiple times (skips if already
    downloaded).
    """
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


download_nltk_data()

_lemmatizer = WordNetLemmatizer()
try:
    _stop_words = set(stopwords.words("english"))
except LookupError:
    download_nltk_data()
    _stop_words = set(stopwords.words("english"))

# A few short question-words are useful to KEEP for FAQ matching
# (e.g. "what", "types", "difference") even though NLTK's default
# stopword list removes some of them. We deliberately do NOT remove
# "what", "how", "why" etc. from the default list, since they help
# distinguish "what is X" from "types of X" style questions.
_KEEP_WORDS = {"what", "how", "why", "which", "who", "where", "when"}
_stop_words = _stop_words - _KEEP_WORDS


def clean_and_tokenize(text: str) -> str:
    """
    Cleans raw text and returns a single space-joined string of
    lemmatized, stopword-free tokens. This normalized string is what
    gets fed into the TF-IDF vectorizer.
    """
    if not text:
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation / special characters (keep letters, numbers, spaces)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # 3. Tokenize
    try:
        tokens = word_tokenize(text)
    except LookupError:
        # Fallback simple split if punkt isn't available for some reason
        tokens = text.split()

    # 4. Remove stopwords + 5. Lemmatize
    cleaned_tokens = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in _stop_words and tok.strip() != ""
    ]

    return " ".join(cleaned_tokens)
