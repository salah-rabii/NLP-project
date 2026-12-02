import re
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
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


def load_and_preprocess_data():
    dataset = load_dataset("Davlan/sib200", "eng_Latn")

    df_train = dataset["train"].to_pandas().drop_duplicates()
    df_validate = dataset["validation"].to_pandas().drop_duplicates()
    df_test = dataset["test"].to_pandas().drop_duplicates()

    for df in [df_train, df_validate, df_test]:
        df["clean_text"] = df["text"].apply(
            lambda text: re.sub(r"\s+", " ", text).strip().lower()
        )

    return df_train, df_validate, df_test


def main():
    print("Loading and preprocessing data...")
    df_train, df_validate, df_test = load_and_preprocess_data()

    X_train = df_train["clean_text"]
    y_train = df_train["category"]

    X_validate = df_validate["clean_text"]
    y_validate = df_validate["category"]

    X_test = df_test["clean_text"]
    y_test = df_test["category"]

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

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_bow, y_train)
        y_pred = model.predict(X_validate_bow)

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


if __name__ == "__main__":
    main()
