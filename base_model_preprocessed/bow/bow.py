import os
import sys
import joblib
import pandas as pd
from datasets import load_dataset, load_from_disk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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
    df_test = dataset["test"].to_pandas().drop_duplicates()

    for df in [df_train, df_validate, df_test]:
        df["clean_text"] = df["text"].apply(preprocess_text)

    return df_train, df_validate, df_test


def main():
    print("Loading and preprocessing data (with stopword removal & lemmatization)...")
    df_train, df_validate, df_test = load_and_preprocess_data()

    # Fit label encoder
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(df_train["category"])
    y_validate = label_encoder.transform(df_validate["category"])
    y_test = label_encoder.transform(df_test["category"])

    X_train = df_train["clean_text"]
    X_validate = df_validate["clean_text"]
    X_test = df_test["clean_text"]

    print("Extracting features using Bag-of-Words (CountVectorizer)...")
    bow = CountVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )

    X_train_bow = bow.fit_transform(X_train)
    X_validate_bow = bow.transform(X_validate)
    X_test_bow = bow.transform(X_test)

    print("Train shape:", X_train_bow.shape)
    print("Validation shape:", X_validate_bow.shape)
    print("Test shape:", X_test_bow.shape)
    print("*" * 60)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results_bow = []
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_bow, y_train)
        y_pred = model.predict(X_validate_bow)
        trained_models[name] = model

        results_bow.append({
            "Model": name,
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

    results_bow_df = pd.DataFrame(results_bow).sort_values(
        by="Macro F1", ascending=False
    ).reset_index(drop=True)

    print("\n--- Bag-of-Words Model Evaluation Results ---")
    print(results_bow_df.round(4))

    # Save artifacts for testing
    saved_models_dir = os.path.join(current_dir, "saved_models")
    os.makedirs(saved_models_dir, exist_ok=True)

    best_model_name = results_bow_df.loc[0, "Model"]
    best_model = trained_models[best_model_name]

    print(f"\nSaving best BoW model ({best_model_name}), vectorizer, and label encoder...")
    joblib.dump(best_model, os.path.join(saved_models_dir, "bow_model.joblib"))
    joblib.dump(bow, os.path.join(saved_models_dir, "bow_vectorizer.joblib"))
    joblib.dump(label_encoder, os.path.join(saved_models_dir, "label_encoder.joblib"))
    # Also save dictionary of all trained models for optional versatility
    joblib.dump(trained_models, os.path.join(saved_models_dir, "all_bow_models.joblib"))
    print(f"Saved artifacts to {saved_models_dir}")


if __name__ == "__main__":
    main()
