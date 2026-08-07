import os
import re
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from io import BytesIO

warnings.filterwarnings("ignore")

import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ----------------------------------------------------------------------------
# Page Config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Stress Detection NLP Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# Constants & Paths
# ----------------------------------------------------------------------------
DATA_PATH = "Stress.csv"
MODELS_DIR = "streamlit_models"
OUTPUTS_DIR = os.path.join(MODELS_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

RESULTS_PATH = os.path.join(MODELS_DIR, "results.json")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "keras_tokenizer.pkl")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
TRAIN_SEQ_PATH = os.path.join(MODELS_DIR, "train_seq.pkl")
TEST_SEQ_PATH = os.path.join(MODELS_DIR, "test_seq.pkl")
BERT_CONFIG_PATH = os.path.join(MODELS_DIR, "bert_config.json")
BERT_WEIGHTS_PATH = os.path.join(MODELS_DIR, "bert_model.safetensors")

# Pre-computed output paths
DATASET_STATS_PATH = os.path.join(OUTPUTS_DIR, "dataset_stats.json")
MISSING_VALUES_CHART = os.path.join(OUTPUTS_DIR, "missing_values.png")
LABEL_DIST_CHART = os.path.join(OUTPUTS_DIR, "label_distribution.png")
WORDCLOUD_PATH = os.path.join(OUTPUTS_DIR, "wordcloud.png")
TOP_WORDS_CHART = os.path.join(OUTPUTS_DIR, "top_words.png")
TOP_WORDS_DATA = os.path.join(OUTPUTS_DIR, "top_words.json")
SPLIT_PIE_CHART = os.path.join(OUTPUTS_DIR, "split_pie.png")
SPLIT_STATS_PATH = os.path.join(OUTPUTS_DIR, "split_stats.json")
COMPARISON_BAR_CHART = os.path.join(OUTPUTS_DIR, "comparison_bar.png")
PREPROCESSED_DATA_PATH = os.path.join(OUTPUTS_DIR, "preprocessed_data.pkl")

MAX_NUM_WORDS = 15000
MAX_SEQUENCE_LENGTH = 150
TFIDF_MAX_FEATURES = 10000

MODEL_NAMES = ['ANN', 'RNN', 'LSTM', 'GRU', 'BiLSTM', 'BERT']

MODEL_COLORS = {
    'ANN': '#7C3AED',
    'RNN': '#EC4899',
    'LSTM': '#06B6D4',
    'GRU': '#F59E0B',
    'BiLSTM': '#10B981',
    'BERT': '#3B82F6'
}

RATIONALE = {
    'ANN': "Artificial Neural Network trained on TF-IDF features (10,000 max features). Serves as a strong feed-forward baseline.",
    'RNN': "Simple Recurrent Neural Network operating on tokenized text sequences. Captures basic word order context.",
    'LSTM': "Long Short-Term Memory network with gating mechanisms to prevent vanishing gradients during long-text sequence processing.",
    'GRU': "Gated Recurrent Unit network offering comparable sequential modelling capability to LSTM with streamlined parameters.",
    'BiLSTM': "Bidirectional LSTM processing sequence context in both forward and backward directions for deep contextual understanding.",
    'BERT': "BERT deep learning model loaded from .safetensors format. Uses bidirectional contextual self-attention for state-of-the-art text classification."
}

STOP_WORDS = set(ENGLISH_STOP_WORDS)

# ----------------------------------------------------------------------------
# Lightweight Helper Functions (no heavy imports)
# ----------------------------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_model_path(name):
    if name == 'BERT':
        return BERT_WEIGHTS_PATH
    return os.path.join(MODELS_DIR, f"{name}.keras")


def get_history_path(name):
    return os.path.join(MODELS_DIR, f"{name}_history.json")


def get_report_path(name):
    return os.path.join(MODELS_DIR, f"{name}_report.json")


def get_cm_path(name):
    return os.path.join(MODELS_DIR, f"{name}_cm.json")


def get_history_chart_path(name, chart_type):
    return os.path.join(OUTPUTS_DIR, f"{name}_{chart_type}_curve.png")


def get_cm_chart_path(name):
    return os.path.join(OUTPUTS_DIR, f"{name}_cm_heatmap.png")


def is_model_saved(name):
    if name == 'BERT':
        return os.path.exists(BERT_WEIGHTS_PATH) and os.path.exists(BERT_CONFIG_PATH)
    return os.path.exists(get_model_path(name))


def load_results():
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_results(res):
    clean_res = {k: float(v) for k, v in res.items()}
    with open(RESULTS_PATH, 'w') as f:
        json.dump(clean_res, f, indent=4)


def load_history(name):
    path = get_history_path(name)
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_history(name, history_dict):
    path = get_history_path(name)
    clean = {k: [float(x) for x in v] for k, v in history_dict.items()}
    with open(path, 'w') as f:
        json.dump(clean, f, indent=4)


def load_report(name):
    path = get_report_path(name)
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_report(name, report_dict):
    with open(get_report_path(name), 'w') as f:
        json.dump(report_dict, f, indent=4)


def load_cm(name):
    path = get_cm_path(name)
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return np.array(json.load(f))
        except Exception:
            return None
    return None


def save_cm(name, cm_matrix):
    cm_list = cm_matrix.tolist() if isinstance(cm_matrix, np.ndarray) else cm_matrix
    with open(get_cm_path(name), 'w') as f:
        json.dump(cm_list, f, indent=4)


# ----------------------------------------------------------------------------
# Data Loading (lightweight - only CSV + pandas)
# ----------------------------------------------------------------------------
@st.cache_data
def load_raw_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def preprocess_dataset(df):
    data = df[['text', 'label']].dropna().copy()
    data['clean_text'] = data['text'].apply(clean_text)
    data['label'] = data['label'].astype(int)
    return data.reset_index(drop=True)


df_raw = load_raw_data()
data = preprocess_dataset(df_raw)
results = load_results()


# ----------------------------------------------------------------------------
# Output Generation & Storage Functions
# (Generate ONCE → store as image/JSON → retrieve on every visit)
# ----------------------------------------------------------------------------
def generate_dataset_stats():
    """Store dataset stats JSON so we never recompute."""
    if os.path.exists(DATASET_STATS_PATH):
        with open(DATASET_STATS_PATH, 'r') as f:
            return json.load(f)

    stats = {
        'total_records': int(df_raw.shape[0]),
        'total_columns': int(df_raw.shape[1]),
        'duplicate_rows': int(df_raw.duplicated().sum()),
        'missing_values': {str(c): int(v) for c, v in df_raw.isnull().sum().items()},
        'label_counts': {str(k): int(v) for k, v in df_raw['label'].value_counts().items()},
        'preview': df_raw.head(10).to_dict(orient='records')
    }
    with open(DATASET_STATS_PATH, 'w') as f:
        json.dump(stats, f, indent=4)
    return stats


def generate_missing_values_chart():
    """Generate missing values bar chart PNG → store → retrieve."""
    if os.path.exists(MISSING_VALUES_CHART):
        return MISSING_VALUES_CHART

    fig, ax = plt.subplots(figsize=(6, 4))
    df_raw.isnull().sum().plot(kind='bar', ax=ax, color='#7C3AED')
    plt.xticks(rotation=45)
    plt.title("Missing Values per Column")
    plt.tight_layout()
    fig.savefig(MISSING_VALUES_CHART, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return MISSING_VALUES_CHART


def generate_label_distribution_chart():
    """Generate label distribution chart PNG → store → retrieve."""
    if os.path.exists(LABEL_DIST_CHART):
        return LABEL_DIST_CHART

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df_raw, x='label', palette=['#06B6D4', '#EC4899'], ax=ax)
    ax.set_xticklabels(['No Stress (0)', 'Stress (1)'])
    ax.set_title("Stress vs Non-Stress Count")
    plt.tight_layout()
    fig.savefig(LABEL_DIST_CHART, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return LABEL_DIST_CHART


def generate_wordcloud():
    """Generate word cloud PNG → store → retrieve."""
    if os.path.exists(WORDCLOUD_PATH):
        return WORDCLOUD_PATH

    from wordcloud import WordCloud
    all_text = " ".join(data['clean_text'])
    wc = WordCloud(width=800, height=400, background_color='white', stopwords=STOP_WORDS).generate(all_text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    fig.savefig(WORDCLOUD_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return WORDCLOUD_PATH


def generate_top_words():
    """Generate top 25 words chart + data → store → retrieve."""
    if os.path.exists(TOP_WORDS_CHART) and os.path.exists(TOP_WORDS_DATA):
        with open(TOP_WORDS_DATA, 'r') as f:
            return TOP_WORDS_CHART, json.load(f)

    counter = Counter()
    for t in data['clean_text']:
        for w in t.split():
            if w not in STOP_WORDS and len(w) > 2:
                counter[w] += 1
    top_list = counter.most_common(25)
    top_words_df = pd.DataFrame(top_list, columns=['word', 'count'])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_words_df['word'][::-1], top_words_df['count'][::-1], color='#10B981')
    ax.set_title("Top 25 Words (Stopwords Excluded)")
    plt.tight_layout()
    fig.savefig(TOP_WORDS_CHART, dpi=150, bbox_inches='tight')
    plt.close(fig)

    with open(TOP_WORDS_DATA, 'w') as f:
        json.dump(top_list, f, indent=4)

    return TOP_WORDS_CHART, top_list


def generate_split_stats():
    """Store train/test split statistics without heavy sklearn import."""
    if os.path.exists(SPLIT_STATS_PATH):
        with open(SPLIT_STATS_PATH, 'r') as f:
            return json.load(f)

    from sklearn.model_selection import train_test_split
    X = data['clean_text']
    y = data['label']
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # also get vocab size from tokenizer if available
    vocab_size = 0
    if os.path.exists(TOKENIZER_PATH):
        with open(TOKENIZER_PATH, 'rb') as f:
            tok = pickle.load(f)
        vocab_size = len(tok.word_index)

    stats = {
        'train_count': int(len(X_train)),
        'test_count': int(len(X_test)),
        'vocab_size': vocab_size
    }
    with open(SPLIT_STATS_PATH, 'w') as f:
        json.dump(stats, f, indent=4)
    return stats


def generate_split_pie_chart(split_stats):
    """Generate train/test split pie chart PNG → store → retrieve."""
    if os.path.exists(SPLIT_PIE_CHART):
        return SPLIT_PIE_CHART

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.pie([split_stats['train_count'], split_stats['test_count']],
           labels=['Train Set (80%)', 'Test Set (20%)'],
           colors=['#7C3AED', '#06B6D4'], autopct='%1.1f%%', startangle=90)
    ax.axis('equal')
    plt.tight_layout()
    fig.savefig(SPLIT_PIE_CHART, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return SPLIT_PIE_CHART


def generate_comparison_bar_chart():
    """Generate comparison bar chart PNG from results.json → store → retrieve."""
    if not results:
        return None

    res_items = []
    for m in MODEL_NAMES:
        if m in results:
            res_items.append({'Model': m, 'Accuracy': float(results[m])})
    if not res_items:
        return None

    df_res = pd.DataFrame(res_items).sort_values('Accuracy', ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(df_res['Model'], df_res['Accuracy'],
                   color=[MODEL_COLORS.get(m, '#333') for m in df_res['Model']])
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Model Comparison - Test Accuracy")
    ax.set_ylim(0, 1.08)
    for bar, val in zip(bars, df_res['Accuracy']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.2%}", ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    fig.savefig(COMPARISON_BAR_CHART, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return COMPARISON_BAR_CHART


def generate_history_charts(name):
    """Generate accuracy and loss curve PNGs for a model → store → retrieve."""
    acc_path = get_history_chart_path(name, 'accuracy')
    loss_path = get_history_chart_path(name, 'loss')

    if os.path.exists(acc_path) and os.path.exists(loss_path):
        return acc_path, loss_path

    hist_data = load_history(name)
    if not hist_data:
        return None, None

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(6, 4))
    acc_key = 'accuracy' if 'accuracy' in hist_data else ('train_acc' if 'train_acc' in hist_data else None)
    val_acc_key = 'val_accuracy' if 'val_accuracy' in hist_data else ('val_acc' if 'val_acc' in hist_data else None)
    if acc_key and hist_data[acc_key]:
        ax.plot(hist_data[acc_key], label='Train Accuracy', color='#7C3AED', marker='o')
    if val_acc_key and hist_data[val_acc_key]:
        ax.plot(hist_data[val_acc_key], label='Val Accuracy', color='#06B6D4', marker='o')
    ax.set_title(f"{name} Accuracy Curve")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.legend()
    plt.tight_layout()
    fig.savefig(acc_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Loss curve
    fig, ax = plt.subplots(figsize=(6, 4))
    loss_key = 'loss' if 'loss' in hist_data else None
    val_loss_key = 'val_loss' if 'val_loss' in hist_data else None
    if loss_key and hist_data[loss_key]:
        ax.plot(hist_data[loss_key], label='Train Loss', color='#EC4899', marker='o')
    if val_loss_key and hist_data[val_loss_key]:
        ax.plot(hist_data[val_loss_key], label='Val Loss', color='#F59E0B', marker='o')
    ax.set_title(f"{name} Loss Curve")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return acc_path, loss_path


def generate_cm_heatmap(name):
    """Generate confusion matrix heatmap PNG → store → retrieve."""
    chart_path = get_cm_chart_path(name)
    if os.path.exists(chart_path):
        return chart_path

    cm = load_cm(name)
    if cm is None:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(np.array(cm), annot=True, fmt='d', cmap='Purples', cbar=False, ax=ax,
                xticklabels=['No Stress', 'Stress'], yticklabels=['No Stress', 'Stress'])
    ax.set_title(f"{name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return chart_path


def invalidate_model_outputs(name):
    """Delete cached output charts for a model so they regenerate after fine-tuning."""
    for suffix in ['accuracy_curve.png', 'loss_curve.png', 'cm_heatmap.png']:
        path = os.path.join(OUTPUTS_DIR, f"{name}_{suffix}")
        if os.path.exists(path):
            os.remove(path)
    # Also invalidate the comparison bar chart since accuracies changed
    if os.path.exists(COMPARISON_BAR_CHART):
        os.remove(COMPARISON_BAR_CHART)


# ----------------------------------------------------------------------------
# Lazy-load heavy libraries only when needed (for fine-tuning & prediction)
# ----------------------------------------------------------------------------
def _load_keras_stack():
    """Import TensorFlow/Keras only when required (fine-tuning or live prediction)."""
    import tensorflow as tf
    import keras
    from keras.models import Sequential, load_model
    from keras.layers import Dense, Dropout, SimpleRNN, LSTM as LSTM_L, GRU as GRU_L, Bidirectional, Embedding
    from keras.optimizers import Adam
    try:
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
    except ImportError:
        try:
            from keras.preprocessing.text import Tokenizer
            from keras.utils import pad_sequences
        except ImportError:
            from keras_preprocessing.text import Tokenizer
            from keras_preprocessing.sequence import pad_sequences
    return {
        'tf': tf, 'keras': keras, 'Sequential': Sequential, 'load_model': load_model,
        'Dense': Dense, 'Dropout': Dropout, 'SimpleRNN': SimpleRNN,
        'LSTM': LSTM_L, 'GRU': GRU_L, 'Bidirectional': Bidirectional,
        'Embedding': Embedding, 'Adam': Adam,
        'Tokenizer': Tokenizer, 'pad_sequences': pad_sequences
    }


def _load_sklearn_metrics():
    """Import sklearn metrics only when required."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    return accuracy_score, classification_report, confusion_matrix


def _load_sklearn_split():
    """Import train_test_split only when required."""
    from sklearn.model_selection import train_test_split
    return train_test_split


# ----------------------------------------------------------------------------
# BERT (.safetensors) Loader & Inference (Resilient Engine)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_bert_model_and_tokenizer():
    if not (os.path.exists(BERT_CONFIG_PATH) and os.path.exists(BERT_WEIGHTS_PATH)):
        return None, None, None

    # 1. Try PyTorch engine
    try:
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        config = AutoConfig.from_pretrained(BERT_CONFIG_PATH)
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        model = AutoModelForSequenceClassification.from_pretrained(
            MODELS_DIR, config=config, use_safetensors=True
        )
        model.eval()
        return model, tokenizer, "pt"
    except Exception:
        # 2. Pure NumPy safetensors engine
        try:
            import safetensors
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_pretrained('bert-base-uncased')
            with safetensors.safe_open(BERT_WEIGHTS_PATH, framework='np') as f:
                weights = {k: f.get_tensor(k) for k in f.keys()}
            return weights, tokenizer, "numpy"
        except Exception as e_np:
            st.warning(f"Error loading BERT model: {e_np}")
            return None, None, None


def _gelu_np(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def _layer_norm_np(x, gamma, beta, eps=1e-12):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def predict_bert(model_or_weights, tokenizer, engine, texts, batch_size=32):
    if not isinstance(texts, list):
        texts = [texts]
    probs = []

    if engine == "pt":
        import torch
        model_or_weights.eval()
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=MAX_SEQUENCE_LENGTH)
            with torch.no_grad():
                logits = model_or_weights(**inputs).logits
                softmax_probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
                probs.extend(softmax_probs.tolist())
    elif engine == "numpy":
        weights = model_or_weights
        num_heads, head_dim = 12, 64
        for text in texts:
            encoded = tokenizer.encode(text)
            input_ids = np.array(encoded.ids[:MAX_SEQUENCE_LENGTH])
            seq_len = len(input_ids)
            attn_mask = np.ones(seq_len)

            w_emb = weights['bert.embeddings.word_embeddings.weight'][input_ids]
            p_emb = weights['bert.embeddings.position_embeddings.weight'][:seq_len]
            t_emb = weights['bert.embeddings.token_type_embeddings.weight'][np.zeros(seq_len, dtype=int)]

            x = w_emb + p_emb + t_emb
            x = _layer_norm_np(x, weights['bert.embeddings.LayerNorm.gamma'], weights['bert.embeddings.LayerNorm.beta'])
            mask = (1.0 - attn_mask[None, None, :]) * -10000.0

            for i in range(12):
                prefix = f'bert.encoder.layer.{i}.'
                q = np.dot(x, weights[prefix + 'attention.self.query.weight'].T) + weights[prefix + 'attention.self.query.bias']
                k = np.dot(x, weights[prefix + 'attention.self.key.weight'].T) + weights[prefix + 'attention.self.key.bias']
                v = np.dot(x, weights[prefix + 'attention.self.value.weight'].T) + weights[prefix + 'attention.self.value.bias']
                q = q.reshape(seq_len, num_heads, head_dim).swapaxes(0, 1)
                k = k.reshape(seq_len, num_heads, head_dim).swapaxes(0, 1)
                v = v.reshape(seq_len, num_heads, head_dim).swapaxes(0, 1)
                scores = np.matmul(q, k.swapaxes(1, 2)) / np.sqrt(head_dim) + mask
                attn_w = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
                attn_w = attn_w / np.sum(attn_w, axis=-1, keepdims=True)
                attn_out = np.matmul(attn_w, v).swapaxes(0, 1).reshape(seq_len, 768)
                self_out = np.dot(attn_out, weights[prefix + 'attention.output.dense.weight'].T) + weights[prefix + 'attention.output.dense.bias']
                x = _layer_norm_np(x + self_out, weights[prefix + 'attention.output.LayerNorm.gamma'], weights[prefix + 'attention.output.LayerNorm.beta'])
                inter = _gelu_np(np.dot(x, weights[prefix + 'intermediate.dense.weight'].T) + weights[prefix + 'intermediate.dense.bias'])
                ffn_out = np.dot(inter, weights[prefix + 'output.dense.weight'].T) + weights[prefix + 'output.dense.bias']
                x = _layer_norm_np(x + ffn_out, weights[prefix + 'output.LayerNorm.gamma'], weights[prefix + 'output.LayerNorm.beta'])

            cls_token = x[0]
            pooled = np.tanh(np.dot(cls_token, weights['bert.pooler.dense.weight'].T) + weights['bert.pooler.dense.bias'])
            logits = np.dot(pooled, weights['classifier.weight'].T) + weights['classifier.bias']
            exp_logits = np.exp(logits - np.max(logits))
            prob_stress = float((exp_logits / np.sum(exp_logits))[1])
            probs.append(prob_stress)

    return np.array(probs)


# ----------------------------------------------------------------------------
# Model Builder (lazy - only called during fine-tuning)
# ----------------------------------------------------------------------------
def build_model_architecture(name, K):
    """Build a Keras model architecture. K is the lazy-loaded Keras module dict."""
    if name == 'ANN':
        model = K['Sequential']([
            K['Dense'](256, activation='relu', input_shape=(TFIDF_MAX_FEATURES,)),
            K['Dropout'](0.4),
            K['Dense'](64, activation='relu'),
            K['Dropout'](0.3),
            K['Dense'](1, activation='sigmoid')
        ], name='ANN')
    elif name == 'RNN':
        model = K['Sequential']([
            K['Embedding'](MAX_NUM_WORDS, 128, input_length=MAX_SEQUENCE_LENGTH),
            K['SimpleRNN'](64),
            K['Dense'](1, activation='sigmoid')
        ], name='RNN')
    elif name == 'LSTM':
        model = K['Sequential']([
            K['Embedding'](MAX_NUM_WORDS, 128, input_length=MAX_SEQUENCE_LENGTH),
            K['LSTM'](64),
            K['Dense'](1, activation='sigmoid')
        ], name='LSTM')
    elif name == 'GRU':
        model = K['Sequential']([
            K['Embedding'](MAX_NUM_WORDS, 128, input_length=MAX_SEQUENCE_LENGTH),
            K['GRU'](64),
            K['Dense'](1, activation='sigmoid')
        ], name='GRU')
    elif name == 'BiLSTM':
        model = K['Sequential']([
            K['Embedding'](MAX_NUM_WORDS, 128, input_length=MAX_SEQUENCE_LENGTH),
            K['Bidirectional'](K['LSTM'](64, return_sequences=True)),
            K['Dropout'](0.3),
            K['Bidirectional'](K['LSTM'](32)),
            K['Dense'](64, activation='relu'),
            K['Dropout'](0.2),
            K['Dense'](32, activation='relu'),
            K['Dense'](1, activation='sigmoid')
        ], name='BiLSTM')
    else:
        raise ValueError(f"Unknown model: {name}")
    model.compile(optimizer=K['Adam'](learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def load_or_create_model_lazy(name, K):
    """Load saved .keras model or build fresh one. K is the lazy Keras dict."""
    path = get_model_path(name)
    if os.path.exists(path):
        return K['load_model'](path)
    return build_model_architecture(name, K)


# ----------------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------------
st.sidebar.title("🧠 Stress Detection NLP")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to:", [
    "About Dataset",
    "Preprocessing",
    "Models & Training",
    "Comparison Results",
    "Best Model",
    "Test Model",
    "Download Model"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(data):,} samples")
if results:
    best_sidebar = max(results, key=results.get)
    st.sidebar.markdown(f"**Best Model:** {best_sidebar} (`{results[best_sidebar]:.1%}`)")
st.sidebar.caption("TensorFlow/Keras & Safetensors Dashboard")

# ============================================================================
# PAGES
# ============================================================================

# ---------------------------------------------------------
# Page 1: About Dataset
# ---------------------------------------------------------
if page == "About Dataset":
    st.title("📊 About the Dataset")
    st.markdown(f"**Source Dataset:** `{DATA_PATH}`")

    # Retrieve stored stats
    stats = generate_dataset_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{stats['total_records']:,}")
    c2.metric("Total Columns", stats['total_columns'])
    c3.metric("Duplicate Rows", stats['duplicate_rows'])

    st.subheader("Dataset Preview")
    st.dataframe(pd.DataFrame(stats['preview']), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Missing Values")
        chart_path = generate_missing_values_chart()
        st.image(chart_path, use_container_width=True)
    with c2:
        st.subheader("Label Distribution")
        chart_path = generate_label_distribution_chart()
        st.image(chart_path, use_container_width=True)

    st.subheader("Word Analysis")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Word Cloud")
        wc_path = generate_wordcloud()
        st.image(wc_path, use_container_width=True)
    with c2:
        st.subheader("Top 25 Frequent Words")
        tw_path, _ = generate_top_words()
        st.image(tw_path, use_container_width=True)

# ---------------------------------------------------------
# Page 2: Preprocessing
# ---------------------------------------------------------
elif page == "Preprocessing":
    st.title("⚙️ Data Preprocessing & Tokenization")

    st.subheader("1. Interactive Text Cleaner")
    sample_text = st.text_area("Sample text from dataset:", value=df_raw['text'].iloc[0] if not df_raw.empty else "", height=100)
    if st.button("Clean Sample Text"):
        st.code(clean_text(sample_text))

    st.subheader("2. Tokenization & Sequence Padding")
    st.markdown(f"Deep learning models require integer sequences padded to length `{MAX_SEQUENCE_LENGTH}`.")

    if st.button("Inspect Sequence Vectorization"):
        K = _load_keras_stack()
        if os.path.exists(TOKENIZER_PATH):
            with open(TOKENIZER_PATH, 'rb') as f:
                tok = pickle.load(f)
        else:
            st.warning("Tokenizer not found. Please fine-tune models first to generate tokenizer.")
            tok = None
        if tok:
            tokens = tok.texts_to_sequences([clean_text(sample_text)])[0]
            padded = K['pad_sequences']([tokens], maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')[0]
            st.write(f"**Token IDs ({len(tokens)} tokens):**")
            st.write(tokens)
            st.write(f"**Padded Sequence (Shape: {padded.shape}):**")
            st.write(padded)

    st.subheader("3. Train / Test Split Breakdown")
    split_stats = generate_split_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Train Samples (80%)", f"{split_stats['train_count']:,}")
    c2.metric("Test Samples (20%)", f"{split_stats['test_count']:,}")
    c3.metric("Vocabulary Size", f"{split_stats['vocab_size']:,} words")

    pie_path = generate_split_pie_chart(split_stats)
    st.image(pie_path, use_container_width=True)

# ---------------------------------------------------------
# Page 3: Models & Training
# ---------------------------------------------------------
elif page == "Models & Training":
    st.title("🤖 Deep Learning Models & Fine-Tuning")
    st.markdown("""
    This application supports **6 Deep Learning models**:
    1. **ANN** (Keras Dense Network on TF-IDF)
    2. **RNN** (Keras Simple Recurrent Neural Network)
    3. **LSTM** (Keras Long Short-Term Memory)
    4. **GRU** (Keras Gated Recurrent Unit)
    5. **BiLSTM** (Keras Bidirectional LSTM)
    6. **BERT** (Deep Learning model loaded from `.safetensors` format)
    """)

    st.subheader("Saved Models & Stored Results Status")
    status_rows = []
    for m in MODEL_NAMES:
        saved = is_model_saved(m)
        acc = results.get(m, None)
        has_rpt = load_report(m) is not None
        has_cm = load_cm(m) is not None
        fmt_type = "Safetensors" if m == 'BERT' else ".keras"
        status_rows.append({
            'Model': m,
            'Format': fmt_type,
            'Model File': '✅ Saved' if saved else '❌ Missing',
            'Report': '✅ Stored' if has_rpt else '❌ Missing',
            'Confusion Matrix': '✅ Stored' if has_cm else '❌ Missing',
            'Test Accuracy': f"{acc:.2%}" if acc is not None else "N/A"
        })
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("⚙️ Fine-Tune / Train Models")
    st.info("Fine-tuning updates model weights, scores, classification reports, confusion matrices, and all stored output charts.")

    c1, c2, c3 = st.columns(3)
    with c1:
        target_model = st.selectbox("Select Model to Fine-Tune:", ["All Models"] + MODEL_NAMES)
    with c2:
        epochs = st.slider("Fine-Tuning Epochs:", min_value=1, max_value=10, value=3)
    with c3:
        batch_size = st.select_slider("Batch Size:", options=[16, 32, 64, 128], value=32)

    lr = st.select_slider("Learning Rate:", options=[0.0001, 0.0005, 0.001, 0.005], value=0.001)

    if st.button("🚀 Fine-Tune Selected Model(s)", type="primary"):
        # Lazy-load heavy dependencies only when fine-tuning
        K = _load_keras_stack()
        accuracy_score, classification_report_fn, confusion_matrix_fn = _load_sklearn_metrics()
        train_test_split = _load_sklearn_split()

        X = data['clean_text']
        y = data['label']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        y_train_np = y_train.values
        y_test_np = y_test.values

        # Load tokenizer & vectorizer
        if os.path.exists(TOKENIZER_PATH):
            with open(TOKENIZER_PATH, 'rb') as f:
                tok = pickle.load(f)
        else:
            tok = K['Tokenizer'](num_words=MAX_NUM_WORDS, oov_token="<OOV>")
            tok.fit_on_texts(X_train)
            with open(TOKENIZER_PATH, 'wb') as f:
                pickle.dump(tok, f)

        if os.path.exists(TFIDF_PATH):
            with open(TFIDF_PATH, 'rb') as f:
                tfidf_vec = pickle.load(f)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            tfidf_vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), min_df=2)
            tfidf_vec.fit(X_train)
            with open(TFIDF_PATH, 'wb') as f:
                pickle.dump(tfidf_vec, f)

        # Sequences
        train_seq = K['pad_sequences'](tok.texts_to_sequences(X_train), maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
        test_seq = K['pad_sequences'](tok.texts_to_sequences(X_test), maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

        X_train_tfidf = tfidf_vec.transform(X_train).toarray()
        X_test_tfidf = tfidf_vec.transform(X_test).toarray()

        models_to_train = MODEL_NAMES if target_model == "All Models" else [target_model]
        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, m_name in enumerate(models_to_train):
            status_text.text(f"Fine-tuning {m_name}...")
            pct = int((idx + 1) / len(models_to_train) * 100)
            progress_bar.progress(pct)

            if m_name == 'BERT':
                b_obj, b_tok, b_eng = load_bert_model_and_tokenizer()
                if b_obj is not None and b_tok is not None:
                    if b_eng == "pt":
                        import torch
                        optimizer = torch.optim.AdamW(b_obj.parameters(), lr=2e-5)
                        b_obj.train()
                        train_texts = X_train.tolist()
                        train_labels = y_train_np.tolist()
                        history_loss = []
                        for ep in range(epochs):
                            ep_loss, num_batches = 0.0, 0
                            for i in range(0, len(train_texts), batch_size):
                                batch_texts = train_texts[i:i+batch_size]
                                batch_lbls = torch.tensor(train_labels[i:i+batch_size], dtype=torch.long)
                                inputs = b_tok(batch_texts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_SEQUENCE_LENGTH)
                                inputs['labels'] = batch_lbls
                                optimizer.zero_grad()
                                outputs = b_obj(**inputs)
                                loss = outputs.loss
                                loss.backward()
                                optimizer.step()
                                ep_loss += loss.item()
                                num_batches += 1
                            history_loss.append(ep_loss / max(1, num_batches))
                        b_obj.save_pretrained(MODELS_DIR, safe_serialization=True)
                        save_history('BERT', {'loss': history_loss})

                    b_probs = predict_bert(b_obj, b_tok, b_eng, X_test.tolist())
                    b_preds = (b_probs >= 0.5).astype(int)
                    acc = float(accuracy_score(y_test_np, b_preds))
                    results['BERT'] = acc
                    rpt = classification_report_fn(y_test_np, b_preds, output_dict=True, target_names=['No Stress', 'Stress'])
                    cm = confusion_matrix_fn(y_test_np, b_preds)
                    save_report('BERT', rpt)
                    save_cm('BERT', cm)
                    invalidate_model_outputs('BERT')
            else:
                model = load_or_create_model_lazy(m_name, K)
                model.compile(optimizer=K['Adam'](learning_rate=lr), loss='binary_crossentropy', metrics=['accuracy'])
                X_tr = X_train_tfidf if m_name == 'ANN' else train_seq
                X_te = X_test_tfidf if m_name == 'ANN' else test_seq

                hist = model.fit(X_tr, y_train_np, validation_data=(X_te, y_test_np),
                                 epochs=epochs, batch_size=batch_size, verbose=0)
                model.save(get_model_path(m_name))

                existing_hist = load_history(m_name) or {}
                new_hist = hist.history
                if existing_hist:
                    for k in new_hist:
                        existing_hist.setdefault(k, []).extend(new_hist[k])
                    save_history(m_name, existing_hist)
                else:
                    save_history(m_name, new_hist)

                preds = (model.predict(X_te, verbose=0) > 0.5).astype(int).flatten()
                acc = float(accuracy_score(y_test_np, preds))
                results[m_name] = acc
                rpt = classification_report_fn(y_test_np, preds, output_dict=True, target_names=['No Stress', 'Stress'])
                cm = confusion_matrix_fn(y_test_np, preds)
                save_report(m_name, rpt)
                save_cm(m_name, cm)
                invalidate_model_outputs(m_name)

        save_results(results)
        status_text.text("✅ Fine-tuning completed!")
        st.success("Fine-tuning completed! All stored results and output charts updated.")
        if hasattr(st, "rerun"):
            st.rerun()
        else:
            st.experimental_rerun()

# ---------------------------------------------------------
# Page 4: Comparison Results
# ---------------------------------------------------------
elif page == "Comparison Results":
    st.title("📈 Comparison Results")

    if not results:
        st.warning("No model evaluation results found. Please fine-tune models first.")
    else:
        # Build ranking table from stored results.json
        res_items = [{'Model': m, 'Accuracy': float(results[m])} for m in MODEL_NAMES if m in results]
        df_res = pd.DataFrame(res_items).sort_values('Accuracy', ascending=False).reset_index(drop=True)

        st.subheader("Model Accuracy Ranking (Retrieved from Stored Results)")
        df_display = df_res.copy()
        df_display['Accuracy'] = df_display['Accuracy'].apply(lambda x: f"{x:.2%}")
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        # Retrieve or generate comparison bar chart
        bar_path = generate_comparison_bar_chart()
        if bar_path:
            st.image(bar_path, use_container_width=True)

        st.subheader("Training & Validation History Curves (Retrieved from Stored Files)")
        selected_hist_model = st.selectbox("Select Model to View History Curves:", MODEL_NAMES)

        acc_chart_path, loss_chart_path = generate_history_charts(selected_hist_model)

        if acc_chart_path and loss_chart_path:
            c1, c2 = st.columns(2)
            with c1:
                st.image(acc_chart_path, use_container_width=True)
            with c2:
                st.image(loss_chart_path, use_container_width=True)
        else:
            if selected_hist_model == 'BERT':
                st.info("BERT is a pre-trained model loaded from `.safetensors` format. Fine-tune BERT in 'Models & Training' to record history curves.")
            else:
                st.info(f"No history curves logged for {selected_hist_model}. Fine-tune this model first.")

# ---------------------------------------------------------
# Page 5: Best Model
# ---------------------------------------------------------
elif page == "Best Model":
    st.title("🏆 Best Performing Model")

    if not results:
        st.warning("No evaluation results available. Fine-tune models first.")
    else:
        best_model_name = max(results, key=results.get)
        best_acc = results[best_model_name]

        c1, c2 = st.columns(2)
        c1.metric("Recommended Top Model", best_model_name)
        c2.metric("Test Set Accuracy", f"{best_acc:.2%}")

        st.subheader("Model Rationale & Architecture")
        st.info(RATIONALE.get(best_model_name, "Top performing model on held-out test data."))

        # Retrieve classification report from stored JSON
        report_dict = load_report(best_model_name)
        if report_dict:
            st.subheader("Classification Report (Retrieved from Stored Files)")
            report_rows = []
            for target, metrics in report_dict.items():
                if isinstance(metrics, dict):
                    report_rows.append({
                        'Class / Metric': target,
                        'Precision': f"{metrics['precision']:.3f}",
                        'Recall': f"{metrics['recall']:.3f}",
                        'F1-Score': f"{metrics['f1-score']:.3f}",
                        'Support': int(metrics['support'])
                    })
            st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

            if 'accuracy' in report_dict:
                st.metric("Overall Test Accuracy", f"{report_dict['accuracy']:.2%}")
        else:
            st.warning(f"No classification report found for {best_model_name}. Fine-tune this model first.")

        # Retrieve confusion matrix heatmap from stored PNG
        cm_chart = generate_cm_heatmap(best_model_name)
        if cm_chart:
            st.subheader("Confusion Matrix (Retrieved from Stored Files)")
            st.image(cm_chart, use_container_width=True)
        else:
            st.warning(f"No confusion matrix found for {best_model_name}. Fine-tune this model first.")

# ---------------------------------------------------------
# Page 6: Test Model (Live Inference - NO caching)
# ---------------------------------------------------------
elif page == "Test Model":
    st.title("🧪 Live Model Inference & Testing")
    st.markdown("Enter text to test real-time stress prediction using fine-tuned models (`.keras` & `.safetensors`).")

    model_option = st.selectbox("Select model for prediction:", MODEL_NAMES)
    user_input = st.text_area("Input Text for Classification:", height=120,
                              placeholder="e.g. I am feeling overwhelmed and extremely anxious with my exams...")

    if st.button("Predict Stress", type="primary"):
        if not user_input.strip():
            st.warning("Please enter non-empty text.")
        else:
            cleaned = clean_text(user_input)

            with st.spinner(f"Running prediction with {model_option}..."):
                if model_option == 'BERT':
                    b_obj, b_tok, b_eng = load_bert_model_and_tokenizer()
                    if b_obj is not None and b_tok is not None:
                        prob = float(predict_bert(b_obj, b_tok, b_eng, [cleaned])[0])
                    else:
                        st.error("BERT model or tokenizer not available.")
                        prob = 0.5
                else:
                    # Lazy-load Keras only when user clicks Predict
                    K = _load_keras_stack()
                    model = load_or_create_model_lazy(model_option, K)

                    if model_option == 'ANN':
                        if os.path.exists(TFIDF_PATH):
                            with open(TFIDF_PATH, 'rb') as f:
                                tfidf_vec = pickle.load(f)
                            vec = tfidf_vec.transform([cleaned]).toarray()
                            prob = float(model.predict(vec, verbose=0)[0][0])
                        else:
                            st.error("TF-IDF vectorizer not found. Fine-tune ANN first.")
                            prob = 0.5
                    else:
                        if os.path.exists(TOKENIZER_PATH):
                            with open(TOKENIZER_PATH, 'rb') as f:
                                tok = pickle.load(f)
                            seq = tok.texts_to_sequences([cleaned])
                            vec = K['pad_sequences'](seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
                            prob = float(model.predict(vec, verbose=0)[0][0])
                        else:
                            st.error("Tokenizer not found. Fine-tune models first.")
                            prob = 0.5

            label = "Stress" if prob >= 0.5 else "No Stress"
            confidence = prob if prob >= 0.5 else (1.0 - prob)

            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", label)
            c2.metric("Stress Probability", f"{prob:.4f}")
            c3.metric("Confidence Level", f"{confidence:.2%}")

            if prob >= 0.5:
                st.error(f"⚠️ **Stress Detected** (Probability: {prob:.2%})")
            else:
                st.success(f"✅ **No Stress Detected** (Probability: {prob:.2%})")

# ---------------------------------------------------------
# Page 7: Download Model
# ---------------------------------------------------------
elif page == "Download Model":
    st.title("💾 Download Models & Artifacts")

    best_m = max(results, key=results.get) if results else 'BERT'
    st.info(f"Recommended Model for deployment: **{best_m}**")

    dl_model_name = st.selectbox("Select Model to Download:", MODEL_NAMES, index=MODEL_NAMES.index(best_m) if best_m in MODEL_NAMES else 0)

    if dl_model_name == 'BERT':
        if os.path.exists(BERT_WEIGHTS_PATH):
            with open(BERT_WEIGHTS_PATH, 'rb') as f:
                st.download_button(label="Download BERT Weights (.safetensors)", data=f.read(),
                                   file_name="bert_model.safetensors", mime="application/octet-stream")
        if os.path.exists(BERT_CONFIG_PATH):
            with open(BERT_CONFIG_PATH, 'rb') as f:
                st.download_button(label="Download BERT Config (.json)", data=f.read(),
                                   file_name="bert_config.json", mime="application/json")
    else:
        m_path = get_model_path(dl_model_name)
        if os.path.exists(m_path):
            with open(m_path, 'rb') as f:
                st.download_button(label=f"Download {dl_model_name} (.keras)", data=f.read(),
                                   file_name=f"{dl_model_name}.keras", mime="application/octet-stream")
        else:
            st.warning(f"{dl_model_name}.keras is not saved yet.")

    st.subheader("Tokenizer & Vectorizer Downloads")
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists(TOKENIZER_PATH):
            with open(TOKENIZER_PATH, 'rb') as f:
                st.download_button(label="Download Keras Tokenizer (.pkl)", data=f.read(),
                                   file_name="keras_tokenizer.pkl", mime="application/octet-stream")
    with c2:
        if os.path.exists(TFIDF_PATH):
            with open(TFIDF_PATH, 'rb') as f:
                st.download_button(label="Download TF-IDF Vectorizer (.pkl)", data=f.read(),
                                   file_name="tfidf_vectorizer.pkl", mime="application/octet-stream")