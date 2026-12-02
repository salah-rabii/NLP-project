import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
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

    print("Extracting features using TF-IDF (TfidfVectorizer)...")
    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_validate_tfidf = tfidf.transform(X_validate)
    X_test_tfidf = tfidf.transform(X_test)

    print("Train shape:", X_train_tfidf.shape)
    print("Validation shape:", X_validate_tfidf.shape)
    print("Test shape:", X_test_tfidf.shape)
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

    results = []

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_validate_tfidf)

        results.append({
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

    results_df = pd.DataFrame(results).sort_values(
        by="Macro F1", ascending=False
    ).reset_index(drop=True)

    print("\n--- TF-IDF Model Evaluation Results ---")
    print(results_df.round(4))

    best_model_name = results_df.loc[0, "Model"]
    print("\nBest Model:", best_model_name)
    print("Best Macro F1:", round(results_df.loc[0, "Macro F1"], 4))

    # Visualize Macro F1 comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="Macro F1"
    )
    plt.title("Model Comparison - Macro F1 (TF-IDF)")
    plt.ylabel("Macro F1 Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    # plt.show()


if __name__ == "__main__":
    main()
