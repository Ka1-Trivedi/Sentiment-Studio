from __future__ import annotations

import json
import re
import string
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "Models"
MODEL_PATH = MODELS_DIR / "sentiment_model.keras"
VECTORIZER_PATH = MODELS_DIR / "text_vectorizer"
NPZ_WEIGHTS_PATH = MODELS_DIR / "model_weights.npz"
VOCAB_PATH = MODELS_DIR / "vocab.json"

MAX_SEQUENCE_LEN = 200
LSTM_UNITS = 128

EMOJI_MAP = {
    ':)': 'smile', ':-)': 'smile', ';d': 'wink', ':-E': 'vampire', ':(': 'sad',
    ':-(': 'sad', ':-<': 'sad', ':P': 'raspberry', ':O': 'surprised',
    ':-@': 'shocked', ':@': 'shocked', ':-$': 'confused', ':\\': 'annoyed',
    ':#': 'mute', ':X': 'mute', ':^)': 'smile', ':-&': 'confused', '$_$': 'greedy',
    '@@': 'eyeroll', ':-!': 'confused', ':-D': 'smile', ':-0': 'yell', 'O.o': 'confused',
    '<(-_-)>': 'robot', 'd[-_-]b': 'dj', ":'-)": 'sadsmile', ';)': 'wink',
    ';-)': 'wink', 'O:-)': 'angel', 'O*-)': 'angel', '(:-D': 'gossip', '=^.^=': 'cat',
}

LogFn = Callable[[str], None]


def _emit(log: LogFn | None, message: str) -> None:
    if log is not None:
        log(message)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _tensor_stats(arr: np.ndarray) -> str:
    return (
        f"shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}, "
        f"mean={arr.mean():.4f}, l2={np.linalg.norm(arr):.4f}"
    )


def clean_text(text: str, log: LogFn | None = None) -> str:
    """Normalize emoticons, strip URLs/mentions/hashtags, and collapse whitespace."""
    normalized = text
    replaced_emojis: list[str] = []
    for emoji, meaning in EMOJI_MAP.items():
        if emoji in normalized:
            replaced_emojis.append(f"{emoji!r} -> {meaning!r}")
            normalized = normalized.replace(emoji, meaning)

    after_emoji = normalized
    normalized = re.sub(r'http\S+', '', normalized)
    normalized = re.sub(r'@\w+', '', normalized)
    normalized = re.sub(r'#\w+', '', normalized)
    normalized = re.sub(r'\s+', ' ', normalized).strip()

    if log is not None:
        _emit(log, f"[PREPROCESS] Raw input          : {text!r}")
        if replaced_emojis:
            _emit(log, f"[PREPROCESS] Emoticon mapping   : {', '.join(replaced_emojis)}")
        else:
            _emit(log, "[PREPROCESS] Emoticon mapping   : (none matched)")
        if after_emoji != normalized:
            _emit(log, f"[PREPROCESS] Regex cleanup      : stripped URLs/@/# or extra spaces")
        _emit(log, f"[PREPROCESS] Cleaned text       : {normalized!r}")

    return normalized


def _run_lstm_direction(
    x: np.ndarray,
    weights_kernel: np.ndarray,
    recurrent_kernel: np.ndarray,
    bias: np.ndarray,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one LSTM pass across the sequence and return (outputs, final_h, final_c)."""
    h = np.zeros(LSTM_UNITS)
    c = np.zeros(LSTM_UNITS)
    outputs: list[np.ndarray] = []

    indices = reversed(range(MAX_SEQUENCE_LEN)) if reverse else range(MAX_SEQUENCE_LEN)
    for t in indices:
        z = np.dot(x[t], weights_kernel) + np.dot(h, recurrent_kernel) + bias
        i = _sigmoid(z[0:LSTM_UNITS])
        f = _sigmoid(z[LSTM_UNITS:2 * LSTM_UNITS])
        c_cand = np.tanh(z[2 * LSTM_UNITS:3 * LSTM_UNITS])
        o = _sigmoid(z[3 * LSTM_UNITS:4 * LSTM_UNITS])
        c = f * c + i * c_cand
        h = o * np.tanh(c)
        outputs.append(h)

    if reverse:
        outputs.reverse()

    return np.array(outputs), h, c


class NumpySentimentEngine:
    """Pure-NumPy Bidirectional LSTM sentiment inference engine."""

    def __init__(
        self,
        weights_path: Path = NPZ_WEIGHTS_PATH,
        vocab_path: Path = VOCAB_PATH,
    ) -> None:
        self.weights_path = weights_path
        self.vocab_path = vocab_path
        self._weights: dict[str, np.ndarray] | None = None
        self._vocab: dict[str, int] | None = None
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self._weights is not None and self._vocab is not None

    def load(self, log: LogFn | None = None) -> None:
        with self._lock:
            if self.is_loaded():
                return

            if not self.weights_path.exists():
                raise FileNotFoundError(f"Missing NumPy weights file: {self.weights_path}")
            if not self.vocab_path.exists():
                raise FileNotFoundError(f"Missing vocabulary file: {self.vocab_path}")

            t0 = time.perf_counter()
            _emit(log, f"[LOAD] Loading weights from {self.weights_path}")
            self._weights = dict(np.load(self.weights_path))
            total_params = sum(arr.size for arr in self._weights.values())
            for key, arr in self._weights.items():
                _emit(log, f"[LOAD]   tensor {key:<16} shape={str(arr.shape):<16} dtype={arr.dtype}")
            weights_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            _emit(log, f"[LOAD] Loading vocabulary from {self.vocab_path}")
            with self.vocab_path.open('r', encoding='utf-8') as vf:
                self._vocab = json.load(vf)
            vocab_ms = (time.perf_counter() - t1) * 1000

            _emit(
                log,
                f"[LOAD] Model ready: {len(self._weights)} tensors ({total_params:,} params) "
                f"in {weights_ms:.1f} ms | vocab={len(self._vocab):,} tokens in {vocab_ms:.1f} ms",
            )

    def predict(self, text: str, log: LogFn | None = None) -> dict[str, object]:
        t_start = time.perf_counter()
        if not self.is_loaded():
            self.load(log=log)

        assert self._weights is not None and self._vocab is not None

        cleaned_text = clean_text(text, log=log)

        with self._lock:
            score = self._infer_cleaned(cleaned_text, log=log)

        is_positive = score >= 0.5
        label = 'Positive' if is_positive else 'Negative'
        confidence = score if is_positive else 1 - score
        total_ms = (time.perf_counter() - t_start) * 1000

        _emit(
            log,
            f"[RESULT] label={label} | score={score:.6f} | "
            f"confidence={round(confidence * 100, 2)}% | latency={total_ms:.2f} ms",
        )

        return {
            'label': label,
            'score': score,
            'confidence': round(confidence * 100, 2),
            'cleaned_text': cleaned_text,
        }

    def _infer_cleaned(self, cleaned_text: str, log: LogFn | None = None) -> float:
        assert self._weights is not None and self._vocab is not None

        # 1. Tokenization & vocabulary lookup
        c_text = cleaned_text.lower().translate(str.maketrans('', '', string.punctuation))
        tokens = c_text.split()
        raw_indices = [self._vocab.get(t, 1) for t in tokens][:MAX_SEQUENCE_LEN]
        oov_count = sum(1 for t in tokens[:MAX_SEQUENCE_LEN] if t not in self._vocab)
        padded_len = MAX_SEQUENCE_LEN - len(raw_indices)
        indices = raw_indices + [0] * padded_len

        if log is not None:
            token_pairs = [
                f"{tok}->{self._vocab.get(tok, 1)}{'(OOV)' if tok not in self._vocab else ''}"
                for tok in tokens[:MAX_SEQUENCE_LEN]
            ]
            _emit(log, f"[TOKENIZE] Lowercased text    : {c_text!r}")
            _emit(log, f"[TOKENIZE] Tokens ({len(tokens)} -> kept {len(raw_indices)}, oov={oov_count}): {', '.join(token_pairs) or '(empty)'}")
            _emit(log, f"[TOKENIZE] Padded sequence    : length={MAX_SEQUENCE_LEN} (zero-pad={padded_len})")

        # 2. Embedding layer
        t_emb = time.perf_counter()
        x = self._weights['embedding_0'][indices]
        _emit(
            log,
            f"[LAYER 1] Embedding(20000,128) : {_tensor_stats(x)} ({(time.perf_counter() - t_emb) * 1000:.2f} ms)",
        )

        # 3. Bidirectional LSTM
        t_lstm = time.perf_counter()
        out_f, h_f, _ = _run_lstm_direction(
            x,
            self._weights['bidirectional_0'],
            self._weights['bidirectional_1'],
            self._weights['bidirectional_2'],
            reverse=False,
        )
        out_b, h_b, _ = _run_lstm_direction(
            x,
            self._weights['bidirectional_3'],
            self._weights['bidirectional_4'],
            self._weights['bidirectional_5'],
            reverse=True,
        )
        bilstm_out = np.concatenate([out_f, out_b], axis=-1)
        lstm_ms = (time.perf_counter() - t_lstm) * 1000
        _emit(log, f"[LAYER 2] BiLSTM Forward(128) : final_h {_tensor_stats(h_f)}")
        _emit(log, f"[LAYER 2] BiLSTM Backward(128): final_h {_tensor_stats(h_b)}")
        _emit(log, f"[LAYER 2] BiLSTM Concat(256)  : {_tensor_stats(bilstm_out)} ({lstm_ms:.2f} ms)")

        # 4. GlobalMaxPooling1D
        pooled = np.maximum.reduce(bilstm_out, axis=0)
        _emit(log, f"[LAYER 3] GlobalMaxPooling1D  : {_tensor_stats(pooled)}")

        # 5. Dense layers
        d1 = np.maximum(0, np.dot(pooled, self._weights['dense_0']) + self._weights['dense_1'])
        _emit(log, f"[LAYER 4] Dense(128, relu)    : active={int(np.count_nonzero(d1))}/128, {_tensor_stats(d1)}")

        d2 = np.maximum(0, np.dot(d1, self._weights['dense_1_0']) + self._weights['dense_1_1'])
        _emit(log, f"[LAYER 5] Dense(64, relu)     : active={int(np.count_nonzero(d2))}/64, {_tensor_stats(d2)}")

        d3 = np.maximum(0, np.dot(d2, self._weights['dense_2_0']) + self._weights['dense_2_1'])
        _emit(log, f"[LAYER 6] Dense(32, relu)     : active={int(np.count_nonzero(d3))}/32, {_tensor_stats(d3)}")

        z_out = np.dot(d3, self._weights['dense_3_0']) + self._weights['dense_3_1']
        score = float(_sigmoid(z_out[0]))
        _emit(log, f"[LAYER 7] Dense(1, sigmoid)   : logit={float(z_out[0]):.6f} -> probability={score:.6f}")

        return score
