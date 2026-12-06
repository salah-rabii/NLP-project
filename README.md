# Multilingual News Topic Classification

A complete NLP project for classifying news articles into seven topics across six languages. The strongest system is a fine-tuned **XLM-RoBERTa** model that reads raw text and predicts the topic without requiring a language selector.

The project also contains traditional machine-learning baselines, LSTM experiments, and a retrieval-augmented generation (RAG) approach, plus an interactive Streamlit interface.

<p align="center">
  <img src="docs/screenshots/home.png" alt="Multilingual News Classifier home screen" width="100%">
</p>

## Results at a glance

| System | Scope | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| **XLM-RoBERTa (main model)** | 6 languages | **87.83%** | **87.40%** |
| GloVe + Logistic Regression | English | 83.33% | 82.96% |
| Word2Vec + Linear SVM | English | 82.84% | 82.23% |
| FastText + Linear SVM | English | 81.37% | 77.22% |
| GloVe + LSTM | English | 74.02% | 72.45% |
| BoW + Linear SVM | English | 72.55% | 70.03% |
| TF-IDF + Linear SVM | English | 71.57% | 67.73% |
| Word2Vec + LSTM | English | 67.65% | 66.40% |
| FastText + LSTM | English | 62.25% | 59.26% |
| RAG (Qwen2.5-0.5B-Instruct) | 6 languages | 35.87% | 26.77% |

The XLM-RoBERTa result is measured on **1,224 held-out articles** (204 per language). The English baseline scores are measured on the 204-article English test split. The RAG score is the mean of the six per-language test results.

---

## Table of contents

- [Dataset](#dataset)
- [Repository layout](#repository-layout)
- [Approaches](#approaches)
  - [1. Traditional machine learning](#1-traditional-machine-learning)
  - [2. LSTM models](#2-lstm-models)
  - [3. XLM-RoBERTa (main model)](#3-xlm-roberta-main-model)
  - [4. Retrieval-augmented generation](#4-retrieval-augmented-generation)
- [Results in detail](#results-in-detail)
- [The Streamlit interface](#the-streamlit-interface)
- [Setup](#setup)
- [Usage](#usage)
- [Notes and limitations](#notes-and-limitations)
- [Acknowledgements](#acknowledgements)

---

## Dataset

The project uses **SIB-200** (`Davlan/sib200`), a topic-classification benchmark built from news-style sentences. This project uses six language configurations:

| Language | Code |
| --- | --- |
| English | `eng_Latn` |
| French | `fra_Latn` |
| Spanish | `spa_Latn` |
| Italian | `ita_Latn` |
| Modern Standard Arabic | `arb_Arab` |
| Moroccan Darija | `ary_Arab` |

Each language has the same seven topic labels:

`entertainment`, `geography`, `health`, `politics`, `science/technology`, `sports`, `travel`

### Split sizes

Per language:

| Split | Articles |
| --- | ---: |
| Train | 701 |
| Validation | 99 |
| Test | 204 |

Combined across the six languages:

| Split | Articles |
| --- | ---: |
| Train | 4,206 |
| Validation | 594 |
| Test | 1,224 |

The dataset is text-only. The language field is metadata used for evaluation slices; the transformer is not given a language ID and no language-detection step is performed.

The `data/` directory is excluded from Git. The notebooks download SIB-200 through the Hugging Face `datasets` library. `load_data.py` contains exploratory checks for nulls, duplicates, label balance, and text normalization. `topic.md` contains sample labeled articles for manual inspection, and `text.txt` is a longer English article used for ad-hoc testing.

---

## Repository layout

```text
NLP_Project/
├── base_model/                       # English baselines on raw text
│   ├── bow/
│   ├── TF-IDF/
│   ├── Word2Vec/
│   ├── GloVe/
│   ├── FastText/
│   └── EDA/
├── base_model_preprocessed/          # English baselines with stopword removal + POS lemmatization
│   ├── preprocessor.py
│   ├── test.py                       # interactive comparison of the saved baselines
│   ├── bow/
│   ├── TF-IDF/
│   ├── Word2Vec/
│   ├── GloVe/
│   ├── FastText/
│   └── EDA/
├── deep_learning_approach/
│   └── LSTM/
│       ├── word2vec_lstm.ipynb
│       ├── glove_lstm.ipynb
│       └── fasttest_lstm.ipynb
├── RAG_approach/
│   ├── rag_multilingual.ipynb        # FAISS retrieval + Qwen2.5-0.5B-Instruct
│   ├── rag_inference.ipynb           # reload saved RAG artifacts
│   └── RAG_English_Text_Classification (2).ipynb
├── transformers_approach/
│   ├── xlm_roberta_base.ipynb        # English-only XLM-R experiment
│   ├── multi_xlm_roberta_base.ipynb  # multilingual training and evaluation
│   ├── inference.py                  # command-line inference
│   ├── streamlit_interface.py        # Streamlit application
│   └── xlm_roberta_base_multilingual/
│       ├── model/                    # exported weights and tokenizer (ignored by Git)
│       ├── evaluation_metrics.json
│       ├── per_language_metrics.csv
│       ├── confusion_matrix.csv
│       ├── classification_report.txt
│       ├── label_mapping.json
│       └── training_log.csv
├── docs/screenshots/                 # README screenshots
├── .streamlit/config.toml            # interface theme
├── load_data.py
├── topic.md
├── text.txt
├── README.md
└── requirements.txt
```

Large generated artifacts are intentionally not committed: dataset files, `saved_models/`, `*.joblib`, transformer weights (`*.safetensors`), checkpoints, tokenizer JSON files, and RAG FAISS indexes. The small evaluation reports are committed so the results can be inspected without downloading the model.

---

## Approaches

### 1. Traditional machine learning

Two variants are provided:

- `base_model/` uses the raw article text.
- `base_model_preprocessed/` lowercases the text, removes English stopwords, and applies POS-aware WordNet lemmatization through `preprocessor.py`.

Five feature representations are compared:

| Features | Representation |
| --- | --- |
| Bag-of-Words | Count vectorizer, 10,000 features, unigrams + bigrams |
| TF-IDF | TF-IDF vectorizer, 10,000 features, unigrams + bigrams |
| Word2Vec | Mean-pooled `word2vec-google-news-300` vectors |
| GloVe | Mean-pooled `glove-wiki-gigaword-100` vectors |
| FastText | Mean-pooled `fasttext-wiki-news-subwords-300` vectors |

Each representation is evaluated with four classifiers: Multinomial Naive Bayes, Logistic Regression, Linear SVM, and Random Forest. The best classifier per representation is selected on validation macro F1 and saved with `joblib`.

English test results (204 articles):

| Features | Best classifier | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Bag-of-Words | Linear SVM | 72.55% | 70.03% |
| TF-IDF | Linear SVM | 71.57% | 67.73% |
| Word2Vec | Linear SVM | 82.84% | 82.23% |
| GloVe | Logistic Regression | 83.33% | 82.96% |
| FastText | Linear SVM | 81.37% | 77.22% |

The saved artifacts can be compared interactively:

```bash
python base_model_preprocessed/test.py
```

### 2. LSTM models

The `deep_learning_approach/LSTM/` notebooks replace the linear classifiers with a recurrent model:

- Pretrained embeddings: Word2Vec, GloVe, or FastText
- Mean-pooled sentence embeddings are replaced by learned embedding lookup
- One LSTM layer with 128 hidden units and dropout 0.3
- Adam optimizer with learning rate `1e-3`
- Batch size 32, up to 25 epochs
- Early stopping with patience 4 on validation macro F1
- Gradient clipping at norm 1.0

The notebooks compute training/validation loss curves, validation macro-F1 curves, confusion matrices, classification reports, and a `predict_article` helper for new text. Final results on the 204-article English test split are:

| Embedding | Best validation macro F1 | Test accuracy | Test precision | Test recall | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word2Vec | 73.53% | 67.65% | 70.44% | 65.38% | 66.40% |
| GloVe | 76.64% | **74.02%** | **74.28%** | **72.18%** | **72.45%** |
| FastText | 67.29% | 62.25% | 60.30% | 59.57% | 59.26% |

Word2Vec selected epoch 12 and stopped at epoch 16, GloVe selected epoch 8 and stopped at epoch 12, and FastText selected epoch 6 and stopped at epoch 10.

### 3. XLM-RoBERTa (main model)

The production model is `FacebookAI/xlm-roberta-base` fine-tuned as a seven-class sequence classifier. It has **278,049,031 parameters** and is trained jointly on the combined training splits of all six languages.

Key training configuration:

| Setting | Value |
| --- | --- |
| Base model | `FacebookAI/xlm-roberta-base` |
| Max sequence length | 256 subword tokens |
| Epochs | 3 |
| Batch size | 8 |
| Gradient accumulation | 1 |
| Effective batch size | 8 |
| Learning rate | `2e-5` |
| Weight decay | 0.01 |
| Warmup ratio | 10% |
| Early stopping patience | 2 |
| Mixed precision | bf16 when supported, otherwise fp16 on GPU |
| Model selection | Best validation macro F1 |

The saved weights come from the **best validation checkpoint** (`checkpoint-1052`), not the last epoch. Validation macro F1 by epoch was `0.7981`, `0.8016`, and `0.7947`, so the second epoch was selected.

#### Evaluation

| Split | Samples | Accuracy | Macro precision | Macro recall | Macro F1 | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 594 | 80.64% | 82.23% | 79.29% | 80.16% | 0.9627 |
| Test | 1,224 | **87.83%** | **88.10%** | **86.90%** | **87.40%** | 0.5731 |

Training took **674.73 seconds** (about 11.2 minutes) on the project hardware. Test inference took **6.56 seconds** for all 1,224 articles, or **5.36 ms per article**.

#### Per-language test results

| Language | Samples | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 204 | 89.22% | 89.35% | 87.93% | 88.37% |
| French | 204 | 87.25% | 88.10% | 87.09% | 87.43% |
| Spanish | 204 | 87.75% | 87.06% | 88.07% | 87.37% |
| Italian | 204 | 88.24% | 88.38% | 88.02% | 88.11% |
| Arabic | 204 | **90.20%** | **92.23%** | 88.27% | **89.91%** |
| Darija | 204 | 84.31% | 85.03% | 82.04% | 83.21% |

Arabic is the strongest language, while Darija is the weakest. The confusion matrix shows that the largest error flows are entertainment → science/technology (20 cases), travel → entertainment (18 cases), and science/technology → travel (20 cases). Science/technology and politics are the most reliably recognized topics.

#### Saved artifacts

The export cell in `multi_xlm_roberta_base.ipynb` writes the model, tokenizer, label mapping, training log, confusion matrix, per-language metrics, classification report, and a JSON summary to:

```text
transformers_approach/xlm_roberta_base_multilingual/
```

The model itself is stored under `model/` and is excluded from Git because it is approximately 1 GB.

### 4. Retrieval-augmented generation

The RAG approach is in `RAG_approach/` and uses:

- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions)
- Vector index: FAISS `IndexFlatIP` with normalized embeddings
- Knowledge base: the 701 training articles for each language
- Retrieval depth: top 3 similar examples
- Generator: `Qwen/Qwen2.5-0.5B-Instruct`

For each language, the prompt contains classification instructions, three retrieved labeled examples, and the article to classify. The generator is constrained to output one of the seven topic names.

Mean test performance across the six languages:

| Language | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Arabic | 35.29% | 27.69% |
| Darija | 29.41% | 21.18% |
| English | 34.31% | 26.04% |
| French | 41.67% | 33.57% |
| Italian | 34.80% | 25.01% |
| Spanish | 39.71% | 27.12% |
| **Mean** | **35.87%** | **26.77%** |

Across 1,224 test articles, 40 predictions (3.27%) were invalid outputs that did not match one of the seven labels. The RAG system is an exploratory comparison, not the production classifier: the 0.5B generator is small, and retrieval quality plus prompt adherence limit the final accuracy. The results CSV is generated in `RAG_approach/rag_artifacts/` by the notebook; that folder is ignored by Git and can be recreated by rerunning the RAG workflow.

---

## Results in detail

The complete evaluation reports are kept next to the trained model:

- `transformers_approach/xlm_roberta_base_multilingual/evaluation_metrics.json`
- `transformers_approach/xlm_roberta_base_multilingual/per_language_metrics.csv`
- `transformers_approach/xlm_roberta_base_multilingual/confusion_matrix.csv`
- `transformers_approach/xlm_roberta_base_multilingual/classification_report.txt`
- `transformers_approach/xlm_roberta_base_multilingual/training_log.csv`
- `RAG_approach/rag_artifacts/multilingual_rag_results.csv`

The Streamlit Performance tab reads these artifacts directly, so the displayed numbers stay in sync with the saved evaluation run.

---

## The Streamlit interface

The interface is implemented in `transformers_approach/streamlit_interface.py` and is designed as an editorial "reading room" rather than a generic dashboard.

Features:

- Three-second animated opening screen, shown once per browser session
- No language selector: paste text in any of the six supported languages
- Example articles, manual paste, and `.txt`/`.md` upload
- Adjustable max tokens (64–512) and number of probability bars (3–7)
- Predicted topic, confidence, full probability distribution, and truncation note
- Downloadable JSON result
- Performance tab with test metrics, per-language scores, and the confusion matrix
- About tab with the training method and model details
- Automatic device selection: CUDA → Apple MPS → CPU

<p align="center">
  <img src="docs/screenshots/splash.png" alt="Opening screen" width="80%">
</p>

| Classification result | Performance view |
| --- | --- |
| ![Classification result](docs/screenshots/classify.png) | ![Performance view](docs/screenshots/performance.png) |

Run the app from the repository root:

```bash
streamlit run transformers_approach/streamlit_interface.py
```

The app loads the model from:

```text
transformers_approach/xlm_roberta_base_multilingual/model/
```

If that directory is missing, export the fine-tuned model with the last cells of `multi_xlm_roberta_base.ipynb` or copy a trained checkpoint into place. The `.streamlit/config.toml` theme is applied automatically when Streamlit is launched from the repository root.

---

## Setup

The project was developed with Python 3.12. A virtual environment is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Transformer model and Streamlit interface
pip install torch transformers accelerate evaluate sentencepiece streamlit

# RAG notebooks
pip install faiss-cpu sentence-transformers
```

Notes:

- `requirements.txt` covers the data-science stack used by the baselines. The transformer and interface dependencies are installed separately because not every workflow needs the 1 GB model.
- The baseline notebooks download pretrained embeddings through `gensim.downloader`: Google News Word2Vec (~1.6 GB), GloVe (~128 MB), and FastText (~958 MB).
- The transformer notebook downloads `FacebookAI/xlm-roberta-base` from Hugging Face.
- The RAG notebook downloads the MiniLM embedding model and `Qwen/Qwen2.5-0.5B-Instruct`.
- A GPU is not required for inference, but it speeds up training. On Apple Silicon the app uses MPS automatically.

---

## Usage

### Web interface

```bash
streamlit run transformers_approach/streamlit_interface.py
```

### Command-line inference

```bash
# Inline text
python transformers_approach/inference.py --text "Le gouvernement a annonce un nouveau plan pour les transports."

# Read from a file
python transformers_approach/inference.py --file article.txt

# JSON output
python transformers_approach/inference.py --file article.txt --json

# Change the truncation length (default 256, hard maximum 512)
python transformers_approach/inference.py --file long_article.txt --max-length 512
```

The CLI prints the predicted category, confidence, and the full probability distribution.

### Train or reproduce the transformer

Open the training notebook in JupyterLab or Colab:

```bash
jupyter lab transformers_approach/multi_xlm_roberta_base.ipynb
```

Run all cells. The notebook downloads the dataset, trains on the six language configurations, selects the best validation checkpoint, evaluates on the held-out test set, and exports the model plus reports.

Training checkpoints are written to `xlm_roberta_sib200_multilingual/` relative to the working directory. The export cell writes the fine-tuned model, tokenizer, and reports to `transformers_approach/xlm_roberta_base_multilingual/` when the working directory is the repository root; adjust the output paths in the final cells if you run the notebook from somewhere else.

### Run the baselines

```bash
python base_model_preprocessed/bow/bow.py
python base_model_preprocessed/TF-IDF/tfidf.py
python base_model_preprocessed/Word2Vec/word2vec.py
python base_model_preprocessed/GloVe/glove.py
python base_model_preprocessed/FastText/fasttext.py
```

### Run the RAG notebooks

Open `RAG_approach/rag_multilingual.ipynb` to build the indexes and evaluate the six languages. `RAG_approach/rag_inference.ipynb` reloads saved artifacts for new articles without rebuilding the FAISS indexes.

---

## Notes and limitations

- **Truncation:** the default is 256 subword tokens, which covers roughly the first 180–200 English words. Longer articles are truncated on the right. XLM-RoBERTa has a hard maximum of 512 subword tokens.
- **No language detection:** the model infers language implicitly through XLM-R's shared multilingual vocabulary and encoder. The `language`/`lang_code` columns are used only for per-language evaluation.
- **Confidence:** the reported value is the softmax probability of the winning class, not a calibrated correctness estimate.
- **Model weights:** the fine-tuned weights are not committed because of their size. Only the evaluation reports and small CSVs are tracked.
- **Baseline scope:** the traditional ML and LSTM experiments are English-only. The transformer and RAG systems cover all six languages.
- **RAG scope:** the RAG experiment is deliberately exploratory and is not used by the Streamlit interface.
- **Manual test material:** `text.txt` and `topic.md` are convenience files for quick manual checks, not part of the training pipeline.

---

## Acknowledgements

- [SIB-200](https://huggingface.co/datasets/Davlan/sib200) for the multilingual topic-classification dataset
- [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base) for the multilingual encoder
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for the RAG generator
- [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) for multilingual sentence embeddings
- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [Streamlit](https://streamlit.io) for the interface
- Gensim for the Word2Vec, GloVe, and FastText pretrained embeddings
