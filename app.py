from __future__ import annotations

import os

# Suppress TensorFlow CUDA warnings before importing TF
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import json
import re
import string
import threading
import shutil
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "Models"
MODEL_PATH = MODELS_DIR / "sentiment_model.keras"
VECTORIZER_PATH = MODELS_DIR / "text_vectorizer"
NPZ_WEIGHTS_PATH = MODELS_DIR / "model_weights.npz"
VOCAB_PATH = MODELS_DIR / "vocab.json"


EMOJI_MAP = {
    ':)': 'smile', ':-)': 'smile', ';d': 'wink', ':-E': 'vampire', ':(': 'sad',
    ':-(': 'sad', ':-<': 'sad', ':P': 'raspberry', ':O': 'surprised',
    ':-@': 'shocked', ':@': 'shocked', ':-$': 'confused', ':\\': 'annoyed',
    ':#': 'mute', ':X': 'mute', ':^)': 'smile', ':-&': 'confused', '$_$': 'greedy',
    '@@': 'eyeroll', ':-!': 'confused', ':-D': 'smile', ':-0': 'yell', 'O.o': 'confused',
    '<(-_-)>': 'robot', 'd[-_-]b': 'dj', ":'-)": 'sadsmile', ';)': 'wink',
    ';-)': 'wink', 'O:-)': 'angel', 'O*-)': 'angel', '(:-D': 'gossip', '=^.^=': 'cat'
}


def clean_text(text: str) -> str:
    normalized = text
    for emoji, meaning in EMOJI_MAP.items():
        normalized = normalized.replace(emoji, meaning)
    normalized = re.sub(r'http\S+', '', normalized)
    normalized = re.sub(r'@\w+', '', normalized)
    normalized = re.sub(r'#\w+', '', normalized)
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized.strip()


def build_sentiment_model():
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(200,), dtype='int32'),
        tf.keras.layers.Embedding(20000, 128),
        tf.keras.layers.SpatialDropout1D(0.3),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.6),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    return model


def load_artifacts():
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

    def copy_to_temp_h5(path: Path) -> Path:
        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        shutil.copyfile(path, temp_path)
        return temp_path

    with MODEL_PATH.open('rb') as model_file:
        model_signature = model_file.read(8)

    if model_signature.startswith(b'\x89HDF\r\n\x1a\n'):
        temp_model_path = copy_to_temp_h5(MODEL_PATH)
        model = build_sentiment_model()
        try:
            model.load_weights(temp_model_path)
        finally:
            if temp_model_path.exists():
                temp_model_path.unlink()
    else:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Prioritize SavedModel directory (has full state) over .keras file (vocabulary not persisted)
    vectorizer_source = None
    if VECTORIZER_PATH.exists() and VECTORIZER_PATH.is_dir():
        vectorizer_source = VECTORIZER_PATH
    else:
        vectorizer_file = MODELS_DIR / 'text_vectorizer.keras'
        if vectorizer_file.exists():
            vectorizer_source = vectorizer_file

    if vectorizer_source is None:
        raise FileNotFoundError('Missing vectorizer artifact in Models/')

    # Load from SavedModel directory or .keras file
    if isinstance(vectorizer_source, Path) and vectorizer_source.is_dir():
        # Use TFSMLayer for legacy SavedModel format (Keras 3 doesn't support direct SavedModel loading)
        vectorizer_model = tf.keras.layers.TFSMLayer(str(vectorizer_source), call_endpoint='serving_default')
    else:
        # Try loading as .keras or HDF5 file
        try:
            vectorizer_model = tf.keras.models.load_model(str(vectorizer_source), compile=False)
        except Exception:
            # If .keras fails, try treating as HDF5
            if vectorizer_source.is_file():
                temp_vectorizer_path = copy_to_temp_h5(vectorizer_source)
                try:
                    vectorizer_model = tf.keras.models.load_model(temp_vectorizer_path, compile=False)
                finally:
                    if temp_vectorizer_path.exists():
                        temp_vectorizer_path.unlink()
            else:
                raise

    return model, vectorizer_model


# ── Lazy-loaded model singleton ──────────────────────────────────────────
# The model is NOT loaded at import time. It is loaded on the first request.
# This lets gunicorn bind to the port immediately so Render doesn't time out.

_numpy_weights = None
_numpy_vocab = None
_model = None
_vectorizer = None
_predict_lock = threading.Lock()


def _run_numpy_infer(cleaned_text: str) -> float:
    global _numpy_weights, _numpy_vocab
    if _numpy_weights is None or _numpy_vocab is None:
        _numpy_weights = dict(np.load(NPZ_WEIGHTS_PATH))
        with open(VOCAB_PATH, 'r', encoding='utf-8') as vf:
            _numpy_vocab = json.load(vf)

    c_text = cleaned_text.lower()
    translator = str.maketrans('', '', string.punctuation)
    c_text = c_text.translate(translator)
    tokens = c_text.split()
    indices = [_numpy_vocab.get(t, 1) for t in tokens][:200]
    indices += [0] * (200 - len(indices))

    # 1. Embedding
    x = _numpy_weights['embedding_0'][indices]

    # 2. Forward LSTM
    W_f = _numpy_weights['bidirectional_0']
    U_f = _numpy_weights['bidirectional_1']
    b_f = _numpy_weights['bidirectional_2']
    h_f = np.zeros(128)
    c_f = np.zeros(128)
    out_f = []
    for t in range(200):
        z = np.dot(x[t], W_f) + np.dot(h_f, U_f) + b_f
        i = 1 / (1 + np.exp(-np.clip(z[0:128], -30, 30)))
        f = 1 / (1 + np.exp(-np.clip(z[128:256], -30, 30)))
        c_cand = np.tanh(z[256:384])
        o = 1 / (1 + np.exp(-np.clip(z[384:512], -30, 30)))
        c_f = f * c_f + i * c_cand
        h_f = o * np.tanh(c_f)
        out_f.append(h_f)
    out_f = np.array(out_f)

    # 3. Backward LSTM
    W_b = _numpy_weights['bidirectional_3']
    U_b = _numpy_weights['bidirectional_4']
    b_b = _numpy_weights['bidirectional_5']
    h_b = np.zeros(128)
    c_b = np.zeros(128)
    out_b = []
    for t in reversed(range(200)):
        z = np.dot(x[t], W_b) + np.dot(h_b, U_b) + b_b
        i = 1 / (1 + np.exp(-np.clip(z[0:128], -30, 30)))
        f = 1 / (1 + np.exp(-np.clip(z[128:256], -30, 30)))
        c_cand = np.tanh(z[256:384])
        o = 1 / (1 + np.exp(-np.clip(z[384:512], -30, 30)))
        c_b = f * c_b + i * c_cand
        h_b = o * np.tanh(c_b)
        out_b.append(h_b)
    out_b.reverse()
    out_b = np.array(out_b)

    # 4. GlobalMaxPooling1D
    pooled = np.maximum.reduce(np.concatenate([out_f, out_b], axis=-1), axis=0)

    # 5. Dense layers
    d1 = np.maximum(0, np.dot(pooled, _numpy_weights['dense_0']) + _numpy_weights['dense_1'])
    d2 = np.maximum(0, np.dot(d1, _numpy_weights['dense_1_0']) + _numpy_weights['dense_1_1'])
    d3 = np.maximum(0, np.dot(d2, _numpy_weights['dense_2_0']) + _numpy_weights['dense_2_1'])
    z_out = np.dot(d3, _numpy_weights['dense_3_0']) + _numpy_weights['dense_3_1']
    return float(1 / (1 + np.exp(-np.clip(z_out[0], -30, 30))))


def _get_models():
    """Load models on first call, return cached models thereafter."""
    global _model, _vectorizer
    if _model is None:
        _model, _vectorizer = load_artifacts()
    return _model, _vectorizer


def predict_sentiment(text: str) -> dict[str, object]:
    cleaned_text = clean_text(text)
    with _predict_lock:
        if NPZ_WEIGHTS_PATH.exists() and VOCAB_PATH.exists():
            score = _run_numpy_infer(cleaned_text)
        else:
            import tensorflow as tf
            model, vectorizer = _get_models()
            vectorized = vectorizer(tf.constant([cleaned_text]))
            if isinstance(vectorized, dict):
                vectorized_text = list(vectorized.values())[0]
            else:
                vectorized_text = vectorized
            score = float(model(vectorized_text, training=False)[0][0])

    is_positive = score >= 0.5
    label = 'Positive' if is_positive else 'Negative'
    confidence = score if is_positive else 1 - score

    return {
        'label': label,
        'score': score,
        'confidence': round(confidence * 100, 2),
        'cleaned_text': cleaned_text,
    }



app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024

from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_port=1, x_prefix=1)


@app.get('/')
def index() -> str:
    return render_template(
        'index.html',
        prediction=None,
        text_value='',
        error=None,
        examples=[
            'I love how this product solved my problem so quickly.',
            'This update broke everything and the experience is frustrating.',
            'The service was fine, but I expected a little more polish.',
        ],
    )


@app.post('/predict')
def predict() -> str:
    text_value = request.form.get('text', '').strip()

    if not text_value:
        return render_template(
            'index.html',
            prediction=None,
            text_value='',
            error='Please enter a sentence or short paragraph to analyze.',
            examples=[
                'I love how this product solved my problem so quickly.',
                'This update broke everything and the experience is frustrating.',
                'The service was fine, but I expected a little more polish.',
            ],
        )

    prediction = predict_sentiment(text_value)
    return render_template(
        'index.html',
        prediction=prediction,
        text_value=text_value,
        error=None,
        examples=[
            'I love how this product solved my problem so quickly.',
            'This update broke everything and the experience is frustrating.',
            'The service was fine, but I expected a little more polish.',
        ],
    )


@app.post('/api/predict')
def api_predict() -> tuple[dict[str, object], int]:
    payload = request.get_json(silent=True) or {}
    text_value = str(payload.get('text', '')).strip()

    if not text_value:
        return {'error': 'Missing text field.'}, 400

    return predict_sentiment(text_value), 200


@app.get('/health')
def health() -> tuple[dict[str, str], int]:
    return {'status': 'ok'}, 200


if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_ENV') == 'development'
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=debug_mode)