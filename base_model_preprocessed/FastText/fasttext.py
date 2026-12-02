import gc
import os
import sys
import re
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset, load_from_disk
import gensim.downloader as api

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.svm import LinearSVC

# Add base_model_preprocessed directory to sys.path to import shared preprocessor
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from preprocessor import preprocess_text


def load_and_preprocess_data():
    local_path = os.path.abspath(os.path.join(current_dir, "..", "..", "data", "sib200"))
    if os.path.exists(local_path):
        dataset = load_from_disk(local_path)
    else:
        dataset = load_dataset("Davlan/sib200", "eng_Latn")

    df_train = dataset["train"].to_pandas().drop_duplicates()
    df_validate = dataset["validation"].to_pandas().drop_duplicates()

    for df in [df_train, df_validate]:
        df["clean_text"] = df["text"].apply(preprocess_text)

    return df_train, df_validate


def create_models():
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }


def sentence_vector(text, word_vectors):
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


def main():
    print("Loading data (with stopword removal & lemmatization)...")
    df_train, df_validate = load_and_preprocess_data()

    X_train = df_train["clean_text"].tolist()
    X_validate = df_validate["clean_text"].tolist()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(df_train["category"])
    y_validate = label_encoder.transform(df_validate["category"])

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validate)}")

    embedding_name = "FastText"
    embedding_path = "fasttext-wiki-news-subwords-300"

    print("\n" + "=" * 80)
    print(f"Loading pretrained {embedding_name} ({embedding_path})...")
    word_vectors = api.load(embedding_path)
    print("Embedding loaded!")
    print(f"Vector dimension: {word_vectors.vector_size}")

    print(f"Creating {embedding_name} sentence vectors (mean pooling)...")
    X_train_emb = np.vstack([
        sentence_vector(text, word_vectors) for text in X_train
    ])
    X_validate_emb = np.vstack([
        sentence_vector(text, word_vectors) for text in X_validate
    ])

    print("Train embeddings shape:", X_train_emb.shape)
    print("Validation embeddings shape:", X_validate_emb.shape)

    results = []
    trained_models = {}
    scalers = {}

    for model_name, model in create_models().items():
        print(f"\nTraining {model_name} with {embedding_name}...")

        # Naive Bayes requires non-negative features
        if model_name == "Naive Bayes":
            scaler = MinMaxScaler()
            X_train_model = scaler.fit_transform(X_train_emb)
            X_validate_model = scaler.transform(X_validate_emb)
            scalers[model_name] = scaler
        else:
            X_train_model = X_train_emb
            X_validate_model = X_validate_emb

        model.fit(X_train_model, y_train)
        y_pred = model.predict(X_validate_model)
        trained_models[model_name] = model

        results.append({
            "Embedding": embedding_name,
            "Classifier": model_name,
            "Accuracy": accuracy_score(y_validate, y_pred),
            "Precision": precision_score(
                y_validate, y_pred, average="macro", zero_division=0
            ),
            "Recall": recall_score(
                y_validate, y_pred, average="macro", zero_division=0
            ),
            "Macro F1": f1_score(
                y_validate, y_pred, average="macro", zero_division=0
            )
        })

        print(f"{embedding_name} + {model_name}: completed!")

    results_df = pd.DataFrame(results).sort_values(
        by="Macro F1", ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS — {embedding_name}")
    print(results_df.round(4).to_string(index=False))

    best_experiment = results_df.iloc[0]
    best_classifier_name = best_experiment["Classifier"]
    print("\nBEST MODEL:")
    print("Classifier:", best_classifier_name)
    print("Accuracy:", round(best_experiment["Accuracy"], 4))
    print("Macro F1:", round(best_experiment["Macro F1"], 4))

    # Save artifacts for testing
    saved_models_dir = os.path.join(current_dir, "saved_models")
    os.makedirs(saved_models_dir, exist_ok=True)

    best_model = trained_models[best_classifier_name]
    print(f"\nSaving best {embedding_name} model ({best_classifier_name}), label encoder, metadata...")
    joblib.dump(best_model, os.path.join(saved_models_dir, "fasttext_model.joblib"))
    joblib.dump(label_encoder, os.path.join(saved_models_dir, "label_encoder.joblib"))
    joblib.dump(trained_models, os.path.join(saved_models_dir, "all_fasttext_models.joblib"))
    joblib.dump({
        "embedding_name": embedding_name,
        "embedding_path": embedding_path,
        "best_classifier": best_classifier_name,
        "scaler": scalers.get(best_classifier_name, None)
    }, os.path.join(saved_models_dir, "metadata.joblib"))
    print(f"Saved artifacts to {saved_models_dir}")

    # Visualization
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Classifier",
        y="Macro F1"
    )
    plt.title(f"Model Comparison - Macro F1 ({embedding_name})")
    plt.ylabel("Macro F1 Score")
    plt.xlabel("Classifier")
    plt.ylim(0, 1)
    plt.tight_layout()
    # plt.show()


if __name__ == "__main__":
    main()
