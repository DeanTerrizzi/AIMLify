"""Text to tokens and back: a character tokenizer, and byte-pair encoding (BPE) as used by GPT models."""


class CharTokenizer:
    """One token per distinct character, numbered in sorted order."""

    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        try:
            return [self.stoi[c] for c in text]
        except KeyError as e:
            raise ValueError(f'character {e.args[0]!r} is not in the vocabulary') from None

    def decode(self, ids):
        return ''.join(self.chars[int(i)] for i in ids)


def _pair_counts(ids):
    """Count adjacent pairs; the dict keeps the order in which pairs first appear."""
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text, num_merges):
    """Learn up to `num_merges` merges over the UTF-8 bytes of `text`. Merge i creates token 256 + i.
    Each round merges the most frequent adjacent pair (ties: the pair that appears first); stops early
    when no pair occurs at least twice."""
    ids = list(text.encode('utf-8'))
    merges = []
    for i in range(num_merges):
        counts = _pair_counts(ids)
        if not counts:
            break
        pair = max(counts, key=counts.get)
        if counts[pair] < 2:
            break
        ids = _merge(ids, pair, 256 + i)
        merges.append(pair)
    return merges


class BPETokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, idx in self.ranks.items():
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            # Apply the earliest-learned merge that is present, exactly as in training.
            pair = min(_pair_counts(ids), key=lambda p: self.ranks.get(p, float('inf')))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, self.ranks[pair])
        return ids

    def decode(self, ids):
        return b''.join(self.vocab[int(i)] for i in ids).decode('utf-8', errors='replace')
