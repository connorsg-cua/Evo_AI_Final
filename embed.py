"""Sentence embeddings (cached)."""
import numpy as np

import config

_model = None
_cache = {}


def embed(texts):
    texts = [t if t.strip() else "(empty)" for t in texts]
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    todo = [t for t in dict.fromkeys(texts) if t not in _cache]
    if todo:
        for t, v in zip(todo, _model.encode(todo, normalize_embeddings=True, batch_size=64)):
            _cache[t] = v
    return np.stack([_cache[t] for t in texts])


def spread(quotes):
    """Mean pairwise cosine distance between a group's quotes (0 for one quote)."""
    if len(quotes) < 2:
        return 0.0
    E = embed(quotes)
    S = E @ E.T
    iu = np.triu_indices(len(quotes), 1)
    return float(np.mean(1 - S[iu]))
