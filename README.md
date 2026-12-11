# Tweet Emotion Detection

Multiclass emotion classification of tweets into four labels — **anger, joy, optimism, sadness** — comparing classical and embedding-based NLP approaches. Final project for the Natural Language Processing course.

- **Dataset:** TweetEval `emotion` (`cardiffnlp/tweet_eval`) — 3,257 train / 374 validation / 1,421 test
- **Primary metric:** Macro-F1 (classes are imbalanced)

## Results

| Approach | Representation | Model | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Classical | TF-IDF (1–2 grams) | Linear SVM | 0.709 | 0.656 |
| Embedding | TF-IDF-weighted GloVe | Logistic Regression | 0.707 | **0.661** |

The two approaches tie; *optimism* (smallest, overlapping class) is the main bottleneck (F1 ≈ 0.45–0.49).

## Pipeline

Run the notebooks in order — each reads the previous stage's output:

| # | Notebook | Does |
|---|---|---|
| 01 | `01_eda.ipynb` | Exploratory data analysis |
| 02 | `02_text_preprocessing.ipynb` | Shared cleaning pipeline → `data/processed/` |
| 03 | `03_text_representation.ipynb` | BoW, TF-IDF, GloVe, Skip-gram → `data/features/` |
| 04 | `04_training_evaluation.ipynb` | Train & tune on validation → `results/models/`, `results/tuning/` |
| 05 | `05_results_comparison.ipynb` | Final test evaluation, comparison & error analysis |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook
```

The dataset auto-downloads on first run of `01_eda.ipynb` (a local copy is kept in `data/`).

## Structure

```
data/         raw + processed splits, saved feature matrices
notebooks/    01–05, the full pipeline
results/      metrics, figures, trained models
doc/          PROJECT.md (full spec), TASK.md (team roles)
```

## Method notes

- **Reproducible:** `random_state=42` everywhere.
- **No leakage:** all vectorizers, weights, and models are fit on the training split only.
- **Honest evaluation:** all tuning/selection is done on validation; the test split is evaluated exactly once.

## Team

| Member | Responsibility |
|---|---|
| Sam Sotheara | EDA |
| Phon Seaklang | Text preprocessing |
| Ty Punleu | Text representation |
| Song Kimleangchhay | Model training & tuning |
| Srey Sitharath | Evaluation, comparison & error analysis |
