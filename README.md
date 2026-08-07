# Stress Detection NLP

A natural language processing project that detects stress from text using multiple deep learning models. Built with Streamlit, TensorFlow/Keras, and scikit-learn, it provides an interactive dashboard for training, evaluating, comparing, and testing stress classification models.

## Features

- **Dataset Exploration**: View dataset statistics, missing values, label distribution, and generate word clouds.
- **Preprocessing Pipeline**: Text cleaning, tokenization, stopword removal, train/test split, padding visualization.
- **Model Training**: Train 5 deep learning models (ANN, Simple RNN, LSTM, GRU, Bidirectional LSTM) with early stopping.
- **Comparison Results**: Rank models by test accuracy and visualize training/validation curves.
- **Best Model Recommendation**: Automatically identifies the best-performing model with classification report and confusion matrix.
- **Live Testing**: Enter custom text and get real-time stress predictions with confidence scores.
- **Model Download**: Download trained models (.keras), tokenizer (.pkl), and TF-IDF vectorizer (.pkl).

## Tech Stack

| Tool | Purpose |
|---|---|
| Streamlit | Web dashboard UI |
| TensorFlow / Keras | Deep learning models |
| scikit-learn | TF-IDF vectorization, evaluation metrics |
| NLTK | Text preprocessing |
| pandas / numpy | Data handling |
| matplotlib / seaborn | Visualization |
| wordcloud | Word cloud generation |

## Project Structure

```
Stress NLP/
├── streamlit_app.py             # Main Streamlit application
├── app.py                        # Legacy/alternative app script
├── Stress.csv                    # Dataset (text + binary label)
├── emotion_sentimen_dataset.csv  # Auxiliary dataset
├── requirements.txt              # Python dependencies
├── streamlit_models/             # Saved models, histories, tokenizer
│   ├── ANN.keras
│   ├── RNN.keras
│   ├── LSTM.keras
│   ├── GRU.keras
│   ├── BiLSTM.keras
│   ├── ANN_history.json
│   ├── RNN_history.json
│   ├── LSTM_history.json
│   ├── GRU_history.json
│   ├── BiLSTM_history.json
│   ├── keras_tokenizer.pkl
│   └── results.json
├── venv/                         # Virtual environment
├── *.ipynb                       # Jupyter notebooks for experimentation
└── README.md                     # This file
```

## Setup

1. Create and activate a virtual environment:

```bash
# Windows (PowerShell)
python -m venv .venv
.\venv\Scripts\Activate.ps1

# Or using cmd
venv\Scripts\activate.bat
```

2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Ensure `Stress.csv` is placed in the project root.

## How to Run

```bash
python -m streamlit run streamlit_app.py
```

Streamlit will open a browser window at `http://localhost:8501`.

## Usage

1. **About Dataset**: Review data stats, check for missing values, and view the label distribution.
2. **Preprocessing**: Inspect text cleaning, tokenization, stopword removal, and train/test split details.
3. **Models & Training**: Click **Train Missing Models** to build all 5 models. Models are cached after the first run.
4. **Comparison Results**: View accuracy rankings and training/validation curves for each model.
5. **Best Model**: See the top-performing model, its rationale, classification report, and confusion matrix.
6. **Test Model**: Input custom text and see stress/no-stress predictions with confidence scores.
7. **Download Model**: Download the best (or any) trained model, tokenizer, and TF-IDF vectorizer from `streamlit_app.py`.

## Dataset

- **Source**: `Stress.csv`
- **Columns**: `text`, `label`
- **Label**: `0 = No Stress`, `1 = Stress`
- Text data is cleaned (lowercased, URLs removed) and split 80/20 into train/test sets.

## Models

| Model | Architecture |
|---|---|
| **ANN** | TF-IDF (10,000 features) → Dense(256) → Dropout(0.4) → Dense(64) → Dropout(0.3) → Dense(1, sigmoid) |
| **Simple RNN** | Embedding(15,000, 128) → SimpleRNN(64) → Dense(1, sigmoid) |
| **LSTM** | Embedding(15,000, 128) → LSTM(64) → Dense(1, sigmoid) |
| **GRU** | Embedding(15,000, 128) → GRU(64) → Dense(1, sigmoid) |
| **BiLSTM** | Embedding(15,000, 128) → BiLSTM(64, return_seq) → Dropout(0.3) → BiLSTM(32) → Dense(64) → Dropout(0.2) → Dense(32) → Dense(1, sigmoid) |

All models use **binary cross-entropy** loss and **Adam** optimizer. Early stopping is applied on validation loss to prevent overfitting.
