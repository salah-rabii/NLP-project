import os
import sys
import re
import joblib
import numpy as np
import pandas as pd
import gensim.downloader as api

# Ensure the directory of this script is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from preprocessor import preprocess_text

# Paths to models and artifacts
BOW_DIR = os.path.join(SCRIPT_DIR, "bow", "saved_models")
TFIDF_DIR = os.path.join(SCRIPT_DIR, "TF-IDF", "saved_models")
WORD2VEC_DIR = os.path.join(SCRIPT_DIR, "Word2Vec", "saved_models")
GLOVE_DIR = os.path.join(SCRIPT_DIR, "GloVe", "saved_models")
FASTTEXT_DIR = os.path.join(SCRIPT_DIR, "FastText", "saved_models")


class ModelPredictor:
    def __init__(self):
        self.bow_model = None
        self.bow_vec = None
        self.bow_le = None

        self.tfidf_model = None
        self.tfidf_vec = None
        self.tfidf_le = None

        self.w2v_model = None
        self.w2v_le = None
        self.w2v_meta = None
        self.w2v_vectors = None

        self.glove_model = None
        self.glove_le = None
        self.glove_meta = None
        self.glove_vectors = None

        self.ft_model = None
        self.ft_le = None
        self.ft_meta = None
        self.ft_vectors = None

    def load_models(self):
        print("=" * 70)
        print("Loading pre-trained models and preprocessing artifacts...")
        print("=" * 70)

        # 1. Bag-of-Words
        print("[1/5] Loading Bag-of-Words (BoW)...")
        bow_model_path = os.path.join(BOW_DIR, "bow_model.joblib")
        bow_vec_path = os.path.join(BOW_DIR, "bow_vectorizer.joblib")
        bow_le_path = os.path.join(BOW_DIR, "label_encoder.joblib")
        if not (os.path.exists(bow_model_path) and os.path.exists(bow_vec_path)):
            raise FileNotFoundError(f"BoW artifacts not found in {BOW_DIR}. Please run bow/bow.py first.")
        self.bow_model = joblib.load(bow_model_path)
        self.bow_vec = joblib.load(bow_vec_path)
        self.bow_le = joblib.load(bow_le_path)

        # 2. TF-IDF
        print("[2/5] Loading TF-IDF...")
        tfidf_model_path = os.path.join(TFIDF_DIR, "tfidf_model.joblib")
        tfidf_vec_path = os.path.join(TFIDF_DIR, "tfidf_vectorizer.joblib")
        tfidf_le_path = os.path.join(TFIDF_DIR, "label_encoder.joblib")
        if not (os.path.exists(tfidf_model_path) and os.path.exists(tfidf_vec_path)):
            raise FileNotFoundError(f"TF-IDF artifacts not found in {TFIDF_DIR}. Please run TF-IDF/tfidf.py first.")
        self.tfidf_model = joblib.load(tfidf_model_path)
        self.tfidf_vec = joblib.load(tfidf_vec_path)
        self.tfidf_le = joblib.load(tfidf_le_path)

        # 3. Word2Vec
        print("[3/5] Loading Word2Vec model & pretrained embeddings...")
        w2v_model_path = os.path.join(WORD2VEC_DIR, "word2vec_model.joblib")
        w2v_le_path = os.path.join(WORD2VEC_DIR, "label_encoder.joblib")
        w2v_meta_path = os.path.join(WORD2VEC_DIR, "metadata.joblib")
        if not os.path.exists(w2v_model_path):
            raise FileNotFoundError(f"Word2Vec artifacts not found in {WORD2VEC_DIR}. Please run Word2Vec/word2vec.py first.")
        self.w2v_model = joblib.load(w2v_model_path)
        self.w2v_le = joblib.load(w2v_le_path)
        self.w2v_meta = joblib.load(w2v_meta_path)
        self.w2v_vectors = api.load(self.w2v_meta.get("embedding_path", "word2vec-google-news-300"))

        # 4. GloVe
        print("[4/5] Loading GloVe model & pretrained embeddings...")
        glove_model_path = os.path.join(GLOVE_DIR, "glove_model.joblib")
        glove_le_path = os.path.join(GLOVE_DIR, "label_encoder.joblib")
        glove_meta_path = os.path.join(GLOVE_DIR, "metadata.joblib")
        if not os.path.exists(glove_model_path):
            raise FileNotFoundError(f"GloVe artifacts not found in {GLOVE_DIR}. Please run GloVe/glove.py first.")
        self.glove_model = joblib.load(glove_model_path)
        self.glove_le = joblib.load(glove_le_path)
        self.glove_meta = joblib.load(glove_meta_path)
        self.glove_vectors = api.load(self.glove_meta.get("embedding_path", "glove-wiki-gigaword-100"))

        # 5. FastText
        print("[5/5] Loading FastText model & pretrained embeddings...")
        ft_model_path = os.path.join(FASTTEXT_DIR, "fasttext_model.joblib")
        ft_le_path = os.path.join(FASTTEXT_DIR, "label_encoder.joblib")
        ft_meta_path = os.path.join(FASTTEXT_DIR, "metadata.joblib")
        if not os.path.exists(ft_model_path):
            raise FileNotFoundError(f"FastText artifacts not found in {FASTTEXT_DIR}. Please run FastText/fasttext.py first.")
        self.ft_model = joblib.load(ft_model_path)
        self.ft_le = joblib.load(ft_le_path)
        self.ft_meta = joblib.load(ft_meta_path)
        self.ft_vectors = api.load(self.ft_meta.get("embedding_path", "fasttext-wiki-news-subwords-300"))

        print("\nAll models and vectorizers loaded successfully!\n")

    @staticmethod
    def _get_gensim_vector(text, word_vectors):
        tokens = re.findall(r"\b\w+\b", text)
        vectors = [
            word_vectors[token]
            for token in tokens
            if token in word_vectors.key_to_index
        ]
        if len(vectors) == 0:
            return np.zeros(word_vectors.vector_size)
        return np.mean(vectors, axis=0)

    @staticmethod
    def _get_fasttext_vector(text, word_vectors):
        tokens = re.findall(r"\b\w+\b", text)
        vectors = []
        for token in tokens:
            try:
                vectors.append(word_vectors.get_vector(token))
            except KeyError:
                continue
        if len(vectors) == 0:
            return np.zeros(word_vectors.vector_size)
        return np.mean(vectors, axis=0)

    def predict(self, raw_text):
        # 1. Apply exact same preprocessing (stopword removal & lemmatization)
        clean_text = preprocess_text(raw_text)

        predictions = {}

        # 1. Bag-of-Words
        bow_feat = self.bow_vec.transform([clean_text])
        bow_pred_idx = self.bow_model.predict(bow_feat)[0]
        bow_category = self.bow_le.inverse_transform([bow_pred_idx])[0]
        predictions["Bag-of-Words (BoW)"] = {
            "Representation": "CountVectorizer (1-2 ngrams)",
            "Classifier": self.bow_model.__class__.__name__,
            "Predicted Category": bow_category
        }

        # 2. TF-IDF
        tfidf_feat = self.tfidf_vec.transform([clean_text])
        tfidf_pred_idx = self.tfidf_model.predict(tfidf_feat)[0]
        tfidf_category = self.tfidf_le.inverse_transform([tfidf_pred_idx])[0]
        predictions["TF-IDF"] = {
            "Representation": "TfidfVectorizer (1-2 ngrams)",
            "Classifier": self.tfidf_model.__class__.__name__,
            "Predicted Category": tfidf_category
        }

        # 3. Word2Vec
        w2v_vec = self._get_gensim_vector(clean_text, self.w2v_vectors).reshape(1, -1)
        if self.w2v_meta.get("scaler"):
            w2v_vec = self.w2v_meta["scaler"].transform(w2v_vec)
        w2v_pred_idx = self.w2v_model.predict(w2v_vec)[0]
        w2v_category = self.w2v_le.inverse_transform([w2v_pred_idx])[0]
        predictions["Word2Vec"] = {
            "Representation": "word2vec-google-news-300 (mean pooling)",
            "Classifier": self.w2v_model.__class__.__name__,
            "Predicted Category": w2v_category
        }

        # 4. GloVe
        glove_vec = self._get_gensim_vector(clean_text, self.glove_vectors).reshape(1, -1)
        if self.glove_meta.get("scaler"):
            glove_vec = self.glove_meta["scaler"].transform(glove_vec)
        glove_pred_idx = self.glove_model.predict(glove_vec)[0]
        glove_category = self.glove_le.inverse_transform([glove_pred_idx])[0]
        predictions["GloVe"] = {
            "Representation": "glove-wiki-gigaword-100 (mean pooling)",
            "Classifier": self.glove_model.__class__.__name__,
            "Predicted Category": glove_category
        }

        # 5. FastText
        ft_vec = self._get_fasttext_vector(clean_text, self.ft_vectors).reshape(1, -1)
        if self.ft_meta.get("scaler"):
            ft_vec = self.ft_meta["scaler"].transform(ft_vec)
        ft_pred_idx = self.ft_model.predict(ft_vec)[0]
        ft_category = self.ft_le.inverse_transform([ft_pred_idx])[0]
        predictions["FastText"] = {
            "Representation": "fasttext-wiki-news-subwords-300 (mean pooling)",
            "Classifier": self.ft_model.__class__.__name__,
            "Predicted Category": ft_category
        }

        return clean_text, predictions


def format_table(predictions):
    rows = []
    for model_name, info in predictions.items():
        rows.append({
            "Feature Extractor": model_name,
            "Classifier Model": info["Classifier"],
            "Feature Representation": info["Representation"],
            "Predicted Category": info["Predicted Category"]
        })
    df = pd.DataFrame(rows)
    return df


def main():
    predictor = ModelPredictor()
    predictor.load_models()

    print("=" * 80)
    print(" " * 22 + "NEWS ARTICLE CATEGORY PREDICTOR")
    print("=" * 80)
    print("Categories available: geography, entertainment, health, politics,")
    print("                     science/technology, sports, travel")
    print("-" * 80)

    # Check if article passed via command line argument
    if len(sys.argv) > 1 and sys.argv[1].strip():
        article = " ".join(sys.argv[1:])
        run_prediction(predictor, article)
        return

    # Interactive loop
    while True:
        print("\nEnter a news article (Ctrl+D to classify, or type 'quit' to stop):")

        try:
            lines = sys.stdin.readlines()
            article = "".join(lines).strip()

        except KeyboardInterrupt:
            print("\nExiting.")
            break

        if not article:
            print("Please enter a non-empty text.")
            continue

        if article.lower() in ["quit", "exit", "q"]:
            print("Exiting.")
            break

        run_prediction(predictor, article)
         
        


def run_prediction(predictor, article):
    print("\n" + "-" * 80)
    print(f"Original Article: {article}")
    clean_text, predictions = predictor.predict(article)
    print(f"Preprocessed Text: {clean_text}")
    print("-" * 80)
    print("\n--- MODEL PREDICTIONS COMPARISON TABLE ---")
    df_results = format_table(predictions)
    print(df_results.to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
