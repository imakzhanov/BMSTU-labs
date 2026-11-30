"""
Векторы документов на основе bge-m3 (BAAI/bge-m3, плотные эмбеддинги, 1024 числа).

Модель грузится через sentence-transformers при первом вызове (~2,2 ГБ, скачивается с
Hugging Face один раз):   pip install sentence-transformers

Эмбеддинги кэшируются в results/embeddings_bge_m3.npz по хешу текста и настроек модели, поэтому при
повторных запусках модель не грузится, если все тексты уже есть в кэше.
"""

import os
from hashlib import sha256

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_NAME = "BAAI/bge-m3"
MAX_SEQ_LENGTH = 512       # модель умеет до 8192 токенов; 512 — экономия памяти на CPU
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "results", "embeddings_bge_m3.npz")

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers

        model_path = os.environ.get("BGE_MODEL_DIR", MODEL_NAME)
        _model = SentenceTransformer(model_path, model_kwargs={"use_safetensors": False})
        _model.max_seq_length = MAX_SEQ_LENGTH
    return _model


def _load_cache() -> dict:
    if not os.path.exists(CACHE):
        return {}
    with np.load(CACHE, allow_pickle=False) as data:
        if "keys" not in data:
            return {}
        return dict(zip(data["keys"].tolist(), data["vectors"]))


def embed_texts(texts: dict) -> dict:
    """{имя: текст} -> {имя: вектор bge-m3 единичной длины}. Считает только то, чего нет в кэше."""
    cache = _load_cache()
    prefix = f"{MODEL_NAME}:{MAX_SEQ_LENGTH}:"
    keys = {name: sha256((prefix + text).encode("utf-8")).hexdigest() for name, text in texts.items()}
    missing = {keys[name]: text for name, text in texts.items() if keys[name] not in cache}
    if missing:
        print(f"bge-m3: считаю эмбеддинги для {len(missing)} текстов (в кэше {len(cache)}) ...", flush=True)
        vecs = _get_model().encode(list(missing.values()), batch_size=1, normalize_embeddings=True,
                                   show_progress_bar=True)
        cache.update(dict(zip(missing, np.asarray(vecs, dtype=np.float32))))
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        cache_keys = sorted(cache)
        np.savez_compressed(CACHE, keys=np.array(cache_keys), vectors=np.vstack([cache[key] for key in cache_keys]))
    return {name: cache[key] for name, key in keys.items()}
