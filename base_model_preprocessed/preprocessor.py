import re
import os
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Setup local NLTK data path if available
nltk_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".venv", "nltk_data"))
if os.path.exists(nltk_path) and nltk_path not in nltk.data.path:
    nltk.data.path.insert(0, nltk_path)

# Download resources if not present (fallback)
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

try:
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("test", wordnet.NOUN)
except LookupError:
    nltk.download("wordnet", quiet=True)
    lemmatizer = WordNetLemmatizer()

try:
    nltk.pos_tag(["test"])
except LookupError:
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)


def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_text(text):
    text = re.sub(r"\s+", " ", str(text)).strip().lower()
    tokens = re.findall(r"\b\w+\b", text)
    # Stopword removal & lemmatization
    pos_tags = nltk.pos_tag(tokens)
    clean_tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
        if word not in stop_words
    ]
    return " ".join(clean_tokens)
