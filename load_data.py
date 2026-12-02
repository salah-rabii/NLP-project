from datasets import load_dataset
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = load_dataset("Davlan/sib200", "eng_Latn")

# print(dataset)


train = dataset["train"]
test = dataset["test"]
validation = dataset["validation"]

# print(train)

df_train = train.to_pandas()
df_test = test.to_pandas()
df_validate = validation.to_pandas()

# print(df_train.head(10))
# print(df_train.head(10))
# print(len(df_test))
# print(len(df_validate))

print("--"*100)
print("1. check the null value")
print(df_train.isna().sum())
print(df_test.isna().sum())
print(df_validate.isna().sum())

print("2. check duplicated value ")
print(df_train.duplicated().sum())
print(df_test.duplicated().sum())
print(df_validate.duplicated().sum())

df_train = df_train.drop_duplicates()
df_test = df_test.drop_duplicates()
df_validate = df_validate.drop_duplicates()

print("3. check types")

print(df_train.dtypes)
print(df_test.dtypes)
print(df_validate.dtypes)


print(df_train["category"].value_counts())
print(df_test["category"].value_counts())
print(df_validate["category"].value_counts())


print("4. remove white spaces")
df_train["text"] = df_train["text"].apply(lambda text: re.sub(r"\s+", " ", text).strip())
df_test["text"] = df_test["text"].apply(lambda text: re.sub(r"\s+", " ", text).strip())
df_validate["text"] = df_validate["text"].apply(lambda text: re.sub(r"\s+", " ", text).strip())


print("4. lower case")
for df in [df_train, df_test, df_validate]:
    df["clean_text"] = df["text"].apply(
        lambda text: re.sub(r"\s+", " ", text).strip().lower()
    )



print("--"*100)
print("1. EDA — Dataset overview")

print("TRAIN")
print("Shape:", df_train.shape)
print("Number of samples:", len(df_train))
print("Columns:", df_train.columns.tolist())

print("\nVALIDATION")
print("Shape:", df_validate.shape)
print("Number of samples:", len(df_validate))

print("\nTEST")
print("Shape:", df_test.shape)
print("Number of samples:", len(df_test))

print("2. EDA — Category distribution")
print("Category distribution in training set:")

category_counts = df_train["category"].value_counts()

category_percentages = df_train["category"].value_counts(normalize=True) * 100

category_distribution = pd.DataFrame({
    "Count": category_counts,
    "Percentage": category_percentages.round(2)
})

print(category_distribution)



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



print("3. EDA — Text length analysis")
df_train["word_count"] = df_train["text"].apply(
    lambda text: len(text.split())
)

print(df_train["word_count"].describe())

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df_train,
    x="word_count",
    bins=30
)

plt.title("Distribution of Text Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

# plt.show()

print("--"*100)
print("modeling part")


X_train = df_train["clean_text"]
y_train = df_train["category"]

X_validate = df_validate["clean_text"]
y_validate = df_validate["category"]

X_test = df_test["clean_text"]
y_test = df_test["category"]

print("Step 2 — Convert text into numerical features (TF-IDF)")
# from sklearn.feature_extraction.text import TfidfVectorizer

# tfidf = TfidfVectorizer(
#     max_features=10000,
#     ngram_range=(1, 2)
# )

# X_train_tfidf = tfidf.fit_transform(X_train)

# X_validate_tfidf = tfidf.transform(X_validate)

# X_test_tfidf = tfidf.transform(X_test)

# print("Train:", X_train_tfidf.shape)
# print("Validation:", X_validate_tfidf.shape)
# print("Test:", X_test_tfidf.shape)

from sklearn.feature_extraction.text import CountVectorizer

bow = CountVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_bow = bow.fit_transform(X_train)
X_validate_bow = bow.transform(X_validate)
X_test_bow = bow.transform(X_test)

print("Train:", X_train_bow.shape)
print("Validation:", X_validate_bow.shape)
print("Test:", X_test_bow.shape)



print("*"*122)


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

# 1. Define models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# # 2. Train and evaluate models
# results = []

# for name, model in models.items():

#     model.fit(X_train_tfidf, y_train)

#     y_pred = model.predict(X_validate_tfidf)

#     results.append({
#         "Model": name,
#         "Accuracy": accuracy_score(y_validate, y_pred),
#         "Precision": precision_score(
#             y_validate, y_pred, average="macro", zero_division=0
#         ),
#         "Recall": recall_score(
#             y_validate, y_pred, average="macro", zero_division=0
#         ),
#         "Macro F1": f1_score(
#             y_validate, y_pred, average="macro", zero_division=0
#         )
#     })

#     print(f"{name} completed!")

# # 3. Compare results
# results_df = pd.DataFrame(results)

# results_df = results_df.sort_values(
#     by="Macro F1",
#     ascending=False
# ).reset_index(drop=True)

# print("\nModel Comparison:")
# print(results_df.round(4))

# # 4. Identify the best model
# best_model_name = results_df.loc[0, "Model"]

# print("\nBest Model:", best_model_name)
# print("Best Macro F1:", round(results_df.loc[0, "Macro F1"], 4))

# # 5. Visualize Macro F1 comparison
# plt.figure(figsize=(10, 5))

# sns.barplot(
#     data=results_df,
#     x="Model",
#     y="Macro F1"
# )

# plt.title("Model Comparison - Macro F1")
# plt.ylabel("Macro F1 Score")
# plt.xlabel("Model")
# plt.ylim(0, 1)
# plt.xticks(rotation=20)
# plt.tight_layout()
# plt.show()


results_bow = []

for name, model in models.items():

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
)

print(results_bow_df.round(4))




