import gc
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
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
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC


def load_and_preprocess_data():
    dataset = load_dataset("Davlan/sib200", "eng_Latn")

    df_train = dataset["train"].to_pandas().drop_duplicates()
    df_validate = dataset["validation"].to_pandas().drop_duplicates()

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
    tokens = re.findall(r"\b\w+\b", text.lower())
    vectors = []

    for token in tokens:
        # FastText can handle subwords / OOV words
        try:
            vectors.append(word_vectors.get_vector(token))
        except KeyError:
            continue

    if len(vectors) == 0:
        return np.zeros(word_vectors.vector_size)

    return np.mean(vectors, axis=0)


def main():
    print("Loading data...")
    df_train, df_validate = load_and_preprocess_data()

    X_train = df_train["text"].tolist()
    X_validate = df_validate["text"].tolist()

    y_train = df_train["category"]
    y_validate = df_validate["category"]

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

    for model_name, model in create_models().items():
        print(f"\nTraining {model_name} with {embedding_name}...")

        # Naive Bayes requires non-negative features
        if model_name == "Naive Bayes":
            scaler = MinMaxScaler()
            X_train_model = scaler.fit_transform(X_train_emb)
            X_validate_model = scaler.transform(X_validate_emb)
        else:
            X_train_model = X_train_emb
            X_validate_model = X_validate_emb

        model.fit(X_train_model, y_train)
        y_pred = model.predict(X_validate_model)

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
        del model, X_train_model, X_validate_model
        gc.collect()

    del word_vectors, X_train_emb, X_validate_emb
    gc.collect()

    results_df = pd.DataFrame(results).sort_values(
        by="Macro F1", ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS — {embedding_name}")
    print(results_df.round(4).to_string(index=False))

    best_experiment = results_df.iloc[0]
    print("\nBEST MODEL:")
    print("Classifier:", best_experiment["Classifier"])
    print("Accuracy:", round(best_experiment["Accuracy"], 4))
    print("Macro F1:", round(best_experiment["Macro F1"], 4))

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
