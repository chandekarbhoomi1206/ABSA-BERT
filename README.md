# Aspect-Level Sentiment Analysis Using Attention

A complete third-year engineering mini-project that predicts **negative**, **neutral**, or **positive** sentiment for a selected aspect. In “The food was excellent but service was slow,” it can predict positive for *food* and negative for *service*.

## Methodology flow chart

```mermaid
flowchart LR
 A[SemEval or CSV Dataset] --> B[Clean and Normalize]
 B --> C[Tokenize Text and Aspect]
 C --> D[70/15/15 Split]
 D --> E[Word Embedding]
 E --> F1[LSTM Baseline]
 E --> F2[BiLSTM plus Aspect Attention]
 F1 --> G[Train and Validate]
 F2 --> G
 G --> H[Accuracy, Macro F1, Confusion Matrix]
 H --> I[Aspect Sentiment Prediction]
```

## Dataset identification and preparation

This project now uses the [Kaggle SemEval-2014 Task 4 mirror](https://www.kaggle.com/datasets/charitarth/semeval-2014-task-4-aspectbasedsentimentanalysis). The downloaded Laptop and Restaurant training XML files are combined and converted with:

```powershell
python scripts/prepare_data.py --kaggle-dir data/raw
```

This creates `data/processed/semeval2014_absa.csv` and reproducible 70/15/15 splits. The Kaggle Phase A/B test files do not contain polarity labels, so the labelled training files are stratified for model evaluation. CSV files must have columns `text`, `aspect`, and `sentiment` (negative/neutral/positive).

## Implementation

- **Baseline:** embedding → LSTM → final hidden state → classifier.
- **Proposed model:** embedding → BiLSTM → aspect representation → aspect-conditioned dot-product attention → classifier.
- The cleaner removes URLs, emoji, punctuation, and special characters. Stop-word removal is deliberately avoided because removing negation such as “not” can reverse sentiment.

## Setup and execution

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The website opens in your browser. Enter a review sentence and the aspect you want to analyze, then click **Analyze sentiment**.

Command-line training and analysis:

```powershell
python scripts/prepare_data.py --kaggle-dir data/raw
python scripts/eda.py
python -m src.train --model lstm --epochs 15
python -m src.train --model attention --epochs 15
```

Train on converted SemEval data:

```powershell
python -m src.train --model attention --epochs 25 --batch-size 32
```

Predict and inspect the strongest attention words:

```powershell
python -m src.predict --checkpoint outputs/attention/best_model.pt --text "The food was excellent but service was slow" --aspect "service"
```

Test the code with `pytest -q`.

## Result generation

Every run writes `best_model.pt`, `history.csv`, `metrics.json`, `confusion_matrix.png`, and exact dataset splits under `outputs/<model>/`.

| Model | Test accuracy | Macro F1 | Purpose |
|---|---:|---:|---|
| LSTM | copy from metrics.json | copy | Context-only baseline |
| BiLSTM + Attention | copy from metrics.json | copy | Aspect-aware proposed model |

Recommended real-data settings: embedding 100, hidden size 128, dropout 0.3, batch size 32, Adam learning rate 0.001, cross-entropy loss, and 20–30 epochs with best validation macro-F1 checkpointing.

## Structure

```text
data/raw/               input and demo dataset
scripts/prepare_data.py SemEval XML and CSV preparation
scripts/eda.py          exploratory data analysis
src/preprocessing.py    cleaning and stratified splits
src/dataset.py          vocabulary and PyTorch dataset
src/models.py           baseline and attention models
src/train.py            training, evaluation, result plots
src/predict.py          single-example inference
tests/                  automated checks
outputs/                generated results
```

## Viva points and limitations

- ABSA handles different opinions about multiple aspects in one sentence.
- BiLSTM uses left and right context; attention changes focus based on the aspect.
- Macro-F1 is useful for imbalanced classes.
- Do not claim benchmark performance from the tiny demo data.
- Future work: GloVe, BERT, multi-head attention, class weighting, and cross-domain evaluation.
