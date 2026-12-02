"""Generating text one token at a time, with temperature and top-k sampling."""
import numpy as np

from minigrad import no_grad


def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, seed=None):
    """Extend each row of idx (B, T integer ids) by max_new_tokens sampled tokens.
    temperature 0 means greedy (always the most likely token)."""
    rng = np.random.default_rng(seed)
    idx = np.array(idx, dtype=np.int64)
    for _ in range(max_new_tokens):
        context = idx[:, -model.block_size :]
        with no_grad():
            logits, _ = model(context)
        logits = logits.data[:, -1, :]
        if temperature == 0:
            next_ids = logits.argmax(axis=-1)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = np.sort(logits, axis=-1)[:, -top_k][:, None]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            next_ids = np.array([rng.choice(len(p), p=p) for p in probs])
        idx = np.concatenate([idx, next_ids[:, None]], axis=1)
    return idx
