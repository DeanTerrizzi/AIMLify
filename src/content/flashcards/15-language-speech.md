---
id: language-speech
title: Language & Speech
description: Classic NLP, retrieval, sequence models, tagging and speech recognition.
icon: Languages
---

Q: TF-IDF
A: Weight a term by its frequency in the document times $\log(N / \text{df})$, its rarity across the $N$ documents. Common words count for little; distinctive ones dominate.

Q: BM25's two refinements over TF-IDF
A: Saturation: the tenth occurrence of a term adds much less than the first (controlled by $k_1$). Length normalisation: long documents don't win just by being long (controlled by $b$).

Q: Zipf's law
A: A word's frequency is roughly inversely proportional to its rank. A few words are everywhere and most are rare, so any vocabulary leaves a long tail of unseen words.

Q: n-gram language models and smoothing
A: Estimate $P(w_t \mid \text{previous } n - 1 \text{ words})$ from counts. Unseen n-grams would get probability 0, so smoothing (add-k, Kneser–Ney) or backing off to shorter contexts is essential.

Q: Skip-gram with negative sampling
A: Train word vectors so a word predicts its neighbours, scoring true (word, context) pairs high and a few random pairs low. Words used in similar contexts end up with similar vectors.

Q: LSTM gates
A: The forget, input and output gates control what the cell state keeps, adds and exposes. The additive cell update lets gradients flow over long spans.

Q: The encoder–decoder bottleneck, and its fix
A: Squeezing a whole source sentence into one fixed vector loses information on long inputs. Attention lets each decoder step look back at every encoder state.

Q: Encoder-only, decoder-only and encoder–decoder models
A: Encoder-only (BERT) reads text in both directions: classification and retrieval. Decoder-only (GPT) generates left to right. Encoder–decoder (T5) maps an input to an output, as in translation.

Q: Masked language modelling
A: Hide some tokens (about 15% in BERT) and predict them from both sides. It learns strong bidirectional representations but doesn't directly generate text.

Q: BLEU and its limits
A: Modified n-gram precision against reference translations, with a penalty for short outputs. It rewards surface overlap, so valid paraphrases score low; learned metrics and human ratings complement it.

Q: BIO tagging
A: Label each token as the Beginning, Inside or Outside of an entity span (B-PER, I-PER, O). It turns span extraction, such as named-entity recognition, into per-token classification.

Q: Tokenizer fairness across languages
A: Subword vocabularies trained mostly on English split other languages into more tokens per word, so the same text costs more, fills the context sooner and often works worse.

Q: Sentence embeddings
A: One vector per sentence, usually from an encoder fine-tuned contrastively on pairs of related sentences, for semantic search and clustering. Averaging a plain language model's token vectors works poorly.

Q: Why dense retrieval misses exact identifiers
A: Embeddings capture meaning, so part numbers, error codes and rare names can land close to similar-looking but different strings. Hybrid search with a lexical index catches exact matches.

Q: Word error rate (WER)
A: (substitutions + deletions + insertions) / number of reference words, from the edit-distance alignment. It can exceed 100%, and normalising case, numbers and punctuation changes it a lot.

Q: Log-mel spectrogram
A: Slice audio into short overlapping windows (say 25 ms, every 10 ms), take a Fourier transform, pool the energies into mel-scale bands that mimic human pitch perception, and take logs. The standard input to speech models.

Q: CTC loss
A: The model emits a label or a blank at every audio frame, and the loss sums over all alignments that collapse to the target text, so speech models can be trained without frame-level alignments.

Q: Speech recognition model families
A: CTC models (fast, frame by frame), transducers (streaming, common on devices) and attention encoder–decoders such as Whisper (strong, usually not streaming).

Q: Beam search versus sampling
A: Beam search keeps the $k$ most probable partial outputs: good when there's one right answer (translation, speech). Sampling gives varied text for open-ended generation, where the most probable text is often dull or repetitive.
