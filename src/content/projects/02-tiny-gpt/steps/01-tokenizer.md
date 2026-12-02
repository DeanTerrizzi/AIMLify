---
id: tokenizer
title: Text to tokens
file: tinygpt/tokenizer.py
xp: 70
minutes: 60
---
--- prompt
Language models don't see text: they see integers called **tokens**. In this project your GPT reads Shakespeare one character at a time, but production models use **byte-pair encoding (BPE)**, and "implement BPE" is a popular interview question. You'll write both.

**`CharTokenizer(text)`**: the vocabulary is every distinct character in `text`, **sorted**, so token `i` is `self.chars[i]`. `encode` maps a string to a list of ids, `decode` maps ids back, and `vocab_size` is the number of characters. Encoding a character outside the vocabulary should raise `ValueError`. Silently skipping unknown characters is how subtle data bugs start.

**BPE** starts from raw UTF-8 bytes (ids 0–255), so any text can be encoded, emoji included. Training repeats one move: find the **most frequent adjacent pair** of ids and replace every occurrence with a **new id** (256, then 257, …). Frequent fragments like `th`, `the` and ` the` become single tokens, so sequences get shorter.

- **`_merge(ids, pair, new_id)`** scans left to right and replaces each non-overlapping occurrence of `pair`. For example, `[97, 97, 97]` with pair `(97, 97)` gives `[256, 97]`.
- **`train_bpe(text, num_merges)`** returns the list of merged pairs in order. Ties go to the pair that **appears first** (`_pair_counts` keeps pairs in order of first appearance, so `max(counts, key=counts.get)` does exactly that). Stop early when no pair occurs at least twice.
- **`BPETokenizer(merges).encode(text)`** must reproduce training: start from bytes and keep applying the **earliest-learned** merge that's present, until none applies. **`decode`** joins each id's bytes (the table `self.vocab` is built for you) and decodes UTF-8.

A worked example. Training on `aaabdaaabac` with 3 merges learns `(a, a)` → 256, then `(256, a)` → 257 (it ties with `(a, b)` but appears first), then `(257, b)` → 258. So `aaab` becomes the single token 258.

--- starter
"""Text to tokens and back: a character tokenizer, and byte-pair encoding (BPE) as used by GPT models."""


class CharTokenizer:
    """One token per distinct character, numbered in sorted order."""

    def __init__(self, text):
        # TODO: self.chars (sorted distinct characters) and a lookup from character to id
        raise NotImplementedError('CharTokenizer')

    @property
    def vocab_size(self):
        # TODO
        raise NotImplementedError('vocab_size')

    def encode(self, text):
        # TODO: raise ValueError for a character that isn't in the vocabulary
        raise NotImplementedError('encode')

    def decode(self, ids):
        # TODO
        raise NotImplementedError('decode')


def _pair_counts(ids):
    """Count adjacent pairs; the dict keeps the order in which pairs first appear."""
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` (scanning left to right) with `new_id`."""
    # TODO
    raise NotImplementedError('_merge')


def train_bpe(text, num_merges):
    """Learn up to `num_merges` merges over the UTF-8 bytes of `text`. Merge i creates token 256 + i.
    Each round merges the most frequent adjacent pair (ties: the pair that appears first); stops early
    when no pair occurs at least twice."""
    ids = list(text.encode('utf-8'))
    # TODO
    raise NotImplementedError('train_bpe')


class BPETokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}  # pair → the id it became
        self.vocab = {i: bytes([i]) for i in range(256)}  # id → the bytes it stands for
        for pair, idx in self.ranks.items():
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def encode(self, text):
        """Bytes, then the earliest-learned merge that is present, again and again, until none applies."""
        ids = list(text.encode('utf-8'))
        # TODO
        raise NotImplementedError('BPETokenizer.encode')

    def decode(self, ids):
        # TODO: join the bytes of every id, then .decode('utf-8', errors='replace')
        raise NotImplementedError('BPETokenizer.decode')

--- hint
`CharTokenizer` needs `self.chars = sorted(set(text))` and `self.stoi = {c: i for i, c in enumerate(self.chars)}`. In `encode`, catch the `KeyError` from the lookup and raise `ValueError` with a helpful message instead.

--- hint
`_merge` is a `while i < len(ids)` loop: if `ids[i], ids[i + 1]` equals the pair, append `new_id` and jump `i += 2`; otherwise append `ids[i]` and step `i += 1`. In `train_bpe`, each round is: count, `pair = max(counts, key=counts.get)`, stop if its count is below 2, merge with `256 + len(merges)`, record the pair.

--- hint
To encode, loop while there are at least two ids. Find the present pair with the lowest rank: `min(_pair_counts(ids), key=lambda p: self.ranks.get(p, float('inf')))`. If that pair isn't in `self.ranks`, no merge applies, so stop. Otherwise merge it into `self.ranks[pair]`.

--- tests
import pytest

from tinygpt.tokenizer import BPETokenizer, CharTokenizer, _merge, train_bpe


def test_char_tokenizer_round_trip():
    tok = CharTokenizer('hello world')
    assert tok.chars == sorted(set('hello world')) and tok.vocab_size == 8
    ids = tok.encode('hello')
    assert ids == [tok.chars.index(c) for c in 'hello']
    assert tok.decode(ids) == 'hello'


def test_char_tokenizer_rejects_unknown_characters():
    with pytest.raises(ValueError):
        CharTokenizer('abc').encode('abz')


def test_merge_is_left_to_right_and_non_overlapping():
    assert _merge([97, 97, 97], (97, 97), 256) == [256, 97]
    assert _merge([1, 2, 3, 1, 2], (1, 2), 300) == [300, 3, 300]
    assert _merge([5], (5, 5), 256) == [5]


def test_bpe_learns_the_worked_example():
    a, b = ord('a'), ord('b')
    assert train_bpe('aaabdaaabac', 3) == [(a, a), (256, a), (257, b)], 'ties go to the pair that appears first'


def test_bpe_stops_when_nothing_repeats():
    assert train_bpe('abcd', 10) == []
    assert len(train_bpe('ab' * 8, 100)) < 100


def test_bpe_encoding_reproduces_training():
    tok = BPETokenizer(train_bpe('aaabdaaabac', 3))
    assert tok.encode('aaabdaaabac') == [258, ord('d'), 258, ord('a'), ord('c')]


def test_bpe_round_trips_unicode_and_compresses():
    text = 'naïve café, déjà vu 🙂 ' * 20
    tok = BPETokenizer(train_bpe(text, 30))
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert len(ids) < len(text.encode('utf-8')) / 2, 'BPE should compress repetitive text'
    assert tok.vocab_size == 256 + len(tok.merges)


def test_bpe_handles_new_text_and_empty_strings():
    tok = BPETokenizer(train_bpe('the cat sat on the mat. the cat sat.', 12))
    ids = tok.encode('the mat sat')
    assert tok.decode(ids) == 'the mat sat' and len(ids) < len('the mat sat')
    assert tok.encode('') == [] and tok.decode([]) == ''
    assert tok.decode(tok.encode('zebra 🦓')) == 'zebra 🦓'
