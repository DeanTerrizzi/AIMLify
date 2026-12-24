---
id: speech
title: Speech Recognition and Audio Models
summary: How machines hear and speak. Waveforms and log-mel spectrograms, the alignment problem and CTC, attention-based and transducer recognisers, self-supervised speech models, Whisper's large-scale weak supervision, word error rate, and how text-to-speech and audio tokens power voice assistants.
minutes: 26
xp: 95
tags: speech, asr, ctc, whisper, wer, audio, tts
added: 0.5.0
---

Speech is the most natural interface people have, and automatic speech recognition (ASR) now runs everywhere: captions, meeting notes, voice search, call-centre analytics, dictation. This lesson covers how audio becomes features, the problem that makes speech different from other sequence tasks, the main model families, and how to measure them.

## From sound to features

A microphone records air pressure many times a second. Speech recognisers usually work at **16 kHz**, so one second of audio is 16,000 numbers. That raw waveform is long and hard to read, so it is usually converted to a picture of which frequencies are present over time:

1. Slide a short window, about **25 ms** long, along the waveform, moving it **10 ms** at a time. That gives 100 frames per second.
2. Take the Fourier transform of each window to measure the energy at each frequency. The result is a **spectrogram**.
3. Group the frequencies into about 80 bands on the **mel scale**, which spaces them the way human hearing does: finely at low pitch, coarsely at high pitch.
4. Take the logarithm, because loudness is perceived roughly logarithmically.

The result, a **log-mel spectrogram**, is a 2-D array of about 80 values per 10 ms frame. It can be processed like an image or a sequence.

A simple augmentation called **SpecAugment** improves robustness a lot: during training, blank out random bands of frequencies and random stretches of time, so the model learns not to rely on any one of them.

## The alignment problem

The labels for training are transcripts, such as "hello world". They don't say which frames belong to which letter. Speech also runs at an uneven pace: a drawn-out vowel can span 30 frames and a consonant 3. With 100 frames per second and perhaps 15 characters per second, the model has to learn the alignment as well as the characters.

## CTC: summing over alignments

**Connectionist temporal classification (CTC)** solves this neatly. The model outputs, for every frame, a probability distribution over the characters plus one extra symbol, the **blank** (written _ here), meaning "nothing new in this frame".

A sequence of per-frame symbols, called a **path**, turns into text by a fixed rule:

1. Merge consecutive repeats.
2. Remove the blanks.

For example, `hh_e_ll_l_oo` becomes `h_e_l_l_o` after merging, then `hello`. Without a blank between them, the two l's would merge into one. The blank is how CTC spells double letters.

Many paths produce the same text. CTC training maximises the **total probability of all of them**:

$$P(y \mid x) = \sum_{\pi \,\to\, y} \; \prod_{t=1}^{T} P(\pi_t \mid x)$$

Here the sum runs over every path $\pi$ that collapses to $y$. That sum has an astronomical number of terms, but a dynamic programme (the forward algorithm, the same idea as in HMMs) computes it in time proportional to the number of frames times the transcript length. The model never needs to be told the alignment.

Decoding can be as simple as taking the most likely symbol in each frame and collapsing (**greedy decoding**). That is fast, but CTC assumes the frames' outputs are independent given the audio, so it has no built-in sense of which words go together. It can write "wreck a nice beach" when you said "recognise speech". Real systems therefore run a **beam search combined with a language model**, often an n-gram model, that scores how likely each word sequence is.

## Attention and transducer models

- **Attention encoder-decoders** (introduced as "Listen, Attend and Spell") treat ASR as seq2seq: an encoder reads the audio and a decoder writes the transcript, attending to the frames it needs. The decoder is itself a language model, so these systems are very accurate. They need the whole utterance before they start, though, so they can't stream, and they can occasionally invent text.
- **Transducers (RNN-T)** combine an audio encoder with a small prediction network over the text so far, joined at every step, and emit output as the audio arrives. They stream naturally and power most **on-device** and live-captioning recognisers.
- **The Conformer** is the encoder that most modern systems use. It interleaves self-attention, for long-range context, with convolutions, for fine local detail.

## Learning from unlabelled audio

Transcribed audio is expensive, and raw audio is plentiful. Self-supervised models learn from audio alone:

- **wav2vec 2.0** masks stretches of the encoded audio and learns, contrastively, to identify the right quantised representation for each masked frame among distractors. After pretraining on 53,000 hours of unlabelled speech, fine-tuning on just **10 minutes** of transcribed audio with CTC produced a usable recogniser on a standard English benchmark.
- **HuBERT** clusters audio features into discrete units and trains the model to predict the units of masked frames, like BERT for sound.

These models opened ASR to languages with very little transcribed data.

## Whisper: weak supervision at scale

**Whisper** (2022) took the opposite route: supervised learning, but on a vast and messy dataset. It used 680,000 hours of audio paired with transcripts gathered from the web, in many languages, filtered by automatic rules but never checked by hand.

- The architecture is a plain transformer encoder-decoder. Audio is split into 30-second windows, giving 3,000 log-mel frames, which a convolutional stem halves before the encoder.
- One model does several tasks. Special tokens at the start of the decoder's output select the task: transcribe or translate to English, which language, and whether to predict timestamps.
- It is **robust**: it works out of the box on accents, noise and domains it was never tuned for, where earlier models trained on clean read speech fell apart.

Its main failure mode follows from training a language-model decoder on loosely matched web data: it can **hallucinate**, producing fluent text that was never spoken, especially during silence, music or noise. Production pipelines add voice-activity detection to skip non-speech, and check outputs where errors matter, such as in medicine or law.

## Measuring recognition: word error rate

ASR is scored with **word error rate (WER)**. Align the hypothesis with the reference transcript using edit distance on words, count the substitutions $S$, deletions $D$ and insertions $I$, and divide by the number of reference words $N$:

$$\text{WER} = \frac{S + D + I}{N}$$

| Reference | the | cat | sat | on | the | mat |
|---|---|---|---|---|---|---|
| Hypothesis | the | cat | **sit** | on | — | mat |

This hypothesis has one substitution and one deletion, so WER = 2/6 ≈ 33%. Because insertions count, WER can exceed 100%.

WER needs care:

- **Normalise first.** Casing, punctuation, "twenty" against "20", and "okay" against "OK" can swing WER by several points without any real difference. Compare systems with the same normaliser.
- **Use character error rate (CER)** for languages written without spaces, such as Chinese and Japanese.
- **Look beyond the average.** Accuracy often differs a lot between accents, dialects and age groups. Report WER per group, as in the fairness lesson.
- **Streaming systems** also track latency, meaning how far behind the speaker the text appears, and the **real-time factor**: processing time divided by audio duration.

## Speaking, and audio as tokens

**Text-to-speech (TTS)** runs the other way. A model turns text into a spectrogram-like representation, and a **vocoder** turns that into a waveform. Neural vocoders made synthetic speech hard to tell from real recordings.

**Neural audio codecs** such as SoundStream and EnCodec compress audio into a few streams of **discrete tokens** using residual vector quantisation: each stage quantises what the previous stages missed. Once audio is tokens, a language model can read and write it, which led to TTS that copies a voice from a few seconds of audio, and to assistants that listen and speak directly instead of chaining ASR, an LLM and TTS.

Other common tasks include **speaker diarisation** (who spoke when) and **keyword spotting** (wake words such as "Hey…", run on tiny always-on chips).

Voice cloning raises serious risks: fraud, impersonation and non-consensual use of someone's voice. Responsible systems get consent before cloning a voice, watermark generated audio, and give people ways to verify that a recording is real.

:::exercise
id: asr-ctc-wer
title: CTC decoding and word error rate
--- prompt
Write three functions:

- `ctc_collapse(labels, blank=0)`: take a list of per-frame label ids, merge consecutive repeats, then remove blanks. Return a list.
- `ctc_greedy(logits, alphabet, blank=0)`: `logits` has shape `(frames, symbols)`. Take the best symbol in each frame, collapse the path, and return the text, using `alphabet[i]` as the character for id `i`.
- `wer(reference, hypothesis)`: split both strings on whitespace, find the minimum number of word substitutions, deletions and insertions that turn the reference into the hypothesis, and divide by the number of reference words.
--- starter
import numpy as np


def ctc_collapse(labels, blank=0):
    return [l for l in labels if l != blank]


def ctc_greedy(logits, alphabet, blank=0):
    return ""


def wer(reference, hypothesis):
    r, h = reference.split(), hypothesis.split()
    return sum(a != b for a, b in zip(r, h)) / len(r)
--- solution
import numpy as np


def ctc_collapse(labels, blank=0):
    out = []
    prev = None
    for label in labels:
        if label != prev and label != blank:
            out.append(label)
        prev = label
    return out


def ctc_greedy(logits, alphabet, blank=0):
    best = np.asarray(logits).argmax(axis=1).tolist()
    return "".join(alphabet[i] for i in ctc_collapse(best, blank))


def wer(reference, hypothesis):
    r, h = reference.split(), hypothesis.split()
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return d[len(r), len(h)] / len(r)
--- tests
import numpy as np

assert list(ctc_collapse([1, 1, 0, 2, 2, 2, 0, 0, 3])) == [1, 2, 3], "Merge repeats, then drop blanks"
assert list(ctc_collapse([5, 5, 5])) == [5], "Repeats with no blank between them merge into one"
assert list(ctc_collapse([5, 5, 0, 5])) == [5, 5], "A blank between repeats keeps both: that's how CTC spells double letters"
assert list(ctc_collapse([0, 0, 0])) == []

alphabet = ["_", "h", "e", "l", "o"]
path = [1, 1, 2, 0, 3, 3, 0, 3, 4, 4, 0]
logits = np.full((len(path), len(alphabet)), -3.0)
logits[np.arange(len(path)), path] = 2.0
assert ctc_greedy(logits, alphabet) == "hello", f"Expected 'hello', got {ctc_greedy(logits, alphabet)!r}"

assert wer("the cat sat on the mat", "the cat sat on the mat") == 0
assert abs(wer("the cat sat on the mat", "the cat sit on mat") - 2 / 6) < 1e-9, "One substitution and one deletion over six reference words"
assert abs(wer("good morning", "good morning to you all") - 3 / 2) < 1e-9, "Insertions count too, so WER can exceed 1"
assert abs(wer("turn the lights off", "turn lights of please") - 3 / 4) < 1e-9
assert abs(wer("a b c", "b c") - 1 / 3) < 1e-9, "The first word was left out: one deletion"
assert abs(wer("b c", "a b c") - 1 / 2) < 1e-9, "One word was inserted at the start"
assert wer("a b", "") == 1, "Recognising nothing deletes every word"
--- hint
For the collapse, walk through the labels remembering the previous raw label (blanks included), and keep a label only if it differs from the previous one and isn't the blank. For WER, fill a table where `d[i][j]` is the edit distance between the first `i` reference words and the first `j` hypothesis words.
:::

:::quiz
Q: With a 10 ms hop between frames, how many log-mel frames does a 30-second clip produce?
= 3000
E: 30 s / 0.01 s = 3,000 frames, which is exactly Whisper's input size.

Q: With _ as the blank, which per-frame path collapses to "book"?
+ b o _ o o k
- b o o o k
- b o o k k
- b _ o k
E: Repeats merge unless a blank separates them, so "oo" needs a blank between the two o's.

Q: A reference has 10 words. The hypothesis has 1 substitution, 1 deletion and 2 insertions. What is the WER?
= 0.4
E: (1 + 1 + 2) / 10 = 0.4, or 40%.

Q: Why do CTC recognisers usually decode with an external language model?
+ CTC doesn't know which word sequences are likely
- CTC can't output the blank symbol without the help of one
- The language model converts audio into spectrograms
- CTC only works with a beam width of 1
E: It treats each frame's output as independent, given the audio. A language model in the beam search fixes errors like "wreck a nice beach".

Q: What is a known failure mode of large weakly supervised recognisers such as Whisper?
+ Writing fluent text that was never said
- Refusing to transcribe accented or quiet speech
- Only working on audio from 8 kHz telephone lines
- Outputting spectrograms instead of written text
E: It happens especially during silence or noise. Voice-activity detection and output checks reduce the risk.

Q: You need live captions that appear while people are still talking, on a phone with no network. Which model family fits best?
+ A streaming transducer (RNN-T) with a Conformer encoder
- A large attention encoder-decoder run on each full recording
- An n-gram language model alone
- A text-to-speech vocoder
E: Transducers emit text as audio arrives and run efficiently on-device.
:::
