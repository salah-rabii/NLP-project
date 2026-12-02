import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset, load_from_disk
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Setup local NLTK data path if available
nltk_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".venv", "nltk_data"))
if os.path.exists(nltk_path) and nltk_path not in nltk.data.path:
    nltk.data.path.insert(0, nltk_path)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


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
    text = re.sub(r"\s+", " ", text).strip().lower()
    tokens = re.findall(r"\b\w+\b", text)
    pos_tags = nltk.pos_tag(tokens)
    clean_tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
        if word not in stop_words
    ]
    return " ".join(clean_tokens)


def main():
    print("Loading dataset...")
    local_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "sib200"))
    if os.path.exists(local_path):
        dataset = load_from_disk(local_path)
    else:
        dataset = load_dataset("Davlan/sib200", "eng_Latn")

    train = dataset["train"]
    test = dataset["test"]
    validation = dataset["validation"]

    df_train = train.to_pandas()
    df_test = test.to_pandas()
    df_validate = validation.to_pandas()

    print("--" * 50)
    print("1. Check Null Values")
    print("\nTrain Nulls:\n", df_train.isna().sum())
    print("\nTest Nulls:\n", df_test.isna().sum())
    print("\nValidation Nulls:\n", df_validate.isna().sum())

    print("\n2. Check Duplicated Values")
    print("Train duplicates:", df_train.duplicated().sum())
    print("Test duplicates:", df_test.duplicated().sum())
    print("Validation duplicates:", df_validate.duplicated().sum())

    # Drop duplicates
    df_train = df_train.drop_duplicates()
    df_test = df_test.drop_duplicates()
    df_validate = df_validate.drop_duplicates()

    print("\n3. Check Data Types")
    print(df_train.dtypes)

    print("\nCategory Value Counts (Train):")
    print(df_train["category"].value_counts())

    print("\n4. Text Cleaning (Whitespace, Lowercase, Stopword Removal & Lemmatization)")
    for df in [df_train, df_test, df_validate]:
        df["clean_text"] = df["text"].apply(preprocess_text)

    print("--" * 50)
    print("5. EDA — Dataset Overview")
    print(f"TRAIN: shape={df_train.shape}, samples={len(df_train)}, columns={df_train.columns.tolist()}")
    print(f"VALIDATION: shape={df_validate.shape}, samples={len(df_validate)}")
    print(f"TEST: shape={df_test.shape}, samples={len(df_test)}")

    print("\n6. EDA — Category Distribution (Train)")
    category_counts = df_train["category"].value_counts()
    category_percentages = df_train["category"].value_counts(normalize=True) * 100
    category_distribution = pd.DataFrame({
        "Count": category_counts,
        "Percentage": category_percentages.round(2)
    })
    print(category_distribution)

    # Plot category distribution
    plt.figure(figsize=(10, 5))
    sns.countplot(
        data=df_train,
        x="category",
        order=df_train["category"].value_counts().index
    )
    plt.title("Category Distribution - Training Set")
    plt.xlabel("Category")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45)
    plt.tight_layout()
    # plt.show()

    print("\n7. EDA — Text Length Analysis (Clean Text)")
    df_train["word_count"] = df_train["clean_text"].apply(lambda t: len(t.split()))
    print(df_train["word_count"].describe())

    # Plot text length distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=df_train,
        x="word_count",
        bins=30
    )
    plt.title("Distribution of Text Lengths (After Preprocessing)")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.tight_layout()
    # plt.show()


if __name__ == "__main__":
    main()
