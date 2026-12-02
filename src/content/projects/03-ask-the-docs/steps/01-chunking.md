---
id: chunking
title: Clean and chunk the documents
file: askdocs/chunking.py
xp: 60
minutes: 45
---
--- prompt
Every retrieval-augmented generation (RAG) system starts the same way: turn messy documents into **chunks**, small, clean passages a retriever can find and a reader can quote. Your corpus is real: all of AIMLify's lessons, sitting in `data/lessons/` as Markdown. They're full of things that would confuse a search engine: quizzes (with deliberately wrong answers!), coding exercises, interactive widgets and code blocks.

`load_lessons()` and the `Chunk` dataclass are written for you. Note `Chunk.search_text`: each chunk is indexed with its lesson title and section heading in front. That's a cheap, well-known trick, because a passage that says "it prevents co-adaptation" is much easier to find when it's labelled *Dropout*. You write:

1. **`clean_markdown(body)`**:
   - **Drop** whole `:::quiz`, `:::exercise` and `:::widget` blocks. Each starts with a line like `:::quiz` and ends at a line that is just `:::`.
   - **Drop** fenced code blocks (between lines starting with ```` ``` ```` or `~~~`).
   - **Keep** the *text inside* other blocks such as `:::callout tip Remember this` or `:::reveal`: remove only their opening and closing lines.
   - Collapse runs of blank lines.
2. **`split_sections(body)`**: split at `## ` headings into `[(heading, text)]`. Text before the first heading belongs to heading `''`, and sections with no text are skipped.
3. **`chunk_words(text, max_words=180, overlap=40)`**: windows of at most `max_words` words, each starting `max_words - overlap` words after the previous one. The **overlap** means a sentence cut at a boundary still appears whole in one chunk. Stop once a window reaches the end of the text. Raise `ValueError` if `overlap >= max_words`.
4. **`build_chunks(lessons, max_words, overlap)`**: clean each lesson, split it, window each section, and create `Chunk(f"{lesson_id}#{n}", lesson_id, title, heading, text)`, numbering `n` from 0 within each lesson.

Chunk size is a real trade-off. Too small, and chunks lose the context that makes them findable. Too large, and one chunk mixes topics, so its score blurs. About 150 to 250 words is a common starting point; your report will show how this one does.

--- starter
"""Turn lesson Markdown into clean, overlapping chunks that a retriever can search."""
import os
import re
from dataclasses import dataclass

# Interactive blocks that are noise for retrieval: quizzes (wrong answers!), coding exercises, widgets.
DROPPED_BLOCKS = ('quiz', 'exercise', 'widget')


@dataclass
class Chunk:
    id: str  # "<lesson_id>#<n>"
    lesson_id: str
    title: str  # the lesson's title
    heading: str  # the section heading ('' for the introduction)
    text: str

    @property
    def search_text(self):
        """What the retrievers index: the text, prefixed with where it came from."""
        return f'{self.title}. {self.heading}. {self.text}' if self.heading else f'{self.title}. {self.text}'


def parse_front_matter(text):
    """(meta, body) for Markdown with an optional '---' front matter block of `key: value` lines."""
    if not text.startswith('---\n'):
        return {}, text
    end = text.find('\n---', 3)
    meta = {}
    for line in text[4:end].split('\n'):
        key, sep, value = line.partition(':')
        if sep:
            meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, text[end + 4 :].lstrip('\n')


def load_lessons(root='data/lessons'):
    """Every lesson under `root` as {'id', 'title', 'body'}, sorted by path."""
    lessons = []
    for dirpath, _, names in sorted(os.walk(root)):
        for name in sorted(names):
            if name.endswith('.md'):
                with open(os.path.join(dirpath, name), encoding='utf-8') as f:
                    meta, body = parse_front_matter(f.read())
                lesson_id = name[:-3]
                lessons.append({'id': lesson_id, 'title': meta.get('title', lesson_id), 'body': body})
    return lessons


def clean_markdown(body):
    """Drop quiz, exercise and widget blocks and fenced code; keep the text inside callouts and reveals."""
    # TODO
    raise NotImplementedError('clean_markdown')


def split_sections(body):
    """[(heading, text)] split at '## ' headings. Text before the first heading has heading ''."""
    # TODO
    raise NotImplementedError('split_sections')


def chunk_words(text, max_words=180, overlap=40):
    """Windows of at most `max_words` words; consecutive windows share `overlap` words."""
    # TODO
    raise NotImplementedError('chunk_words')


def build_chunks(lessons, max_words=180, overlap=40):
    """Clean every lesson, split it into sections, and window each section into chunks."""
    # TODO
    raise NotImplementedError('build_chunks')

--- hint
`clean_markdown` is one pass over the lines with two flags: `skipping` (inside a dropped block) and `fenced` (inside code). Check `skipping` first: a dropped block ends at a line that is exactly `:::`. Then handle fences. Then `re.match(r'^:::(\w+)', stripped)` spots any opening line: set `skipping` if its name is in `DROPPED_BLOCKS`, and either way don't keep the line. A bare `:::` line closing a kept block is dropped too.

--- hint
For `split_sections`, collect lines until you meet `re.match(r'^##\s+(.+)$', line)`. Then close the current section (if its text isn't empty) and start a new one with that heading. Don't forget to close the last section after the loop.

--- hint
`chunk_words`: `words = text.split()`, `step = max_words - overlap`, then `for start in range(0, len(words), step)` append `' '.join(words[start:start + max_words])` and `break` once `start + max_words >= len(words)`. Short texts give a single chunk, and empty text gives `[]`.

--- tests
import pytest

from askdocs.chunking import Chunk, build_chunks, chunk_words, clean_markdown, load_lessons, split_sections

SAMPLE = '''Intro text about models.

## First section
Some words here.

:::quiz
Q: What is two plus two?
+ four
- five
:::

:::callout tip Remember this
Keep the callout text.
:::

```python
print('code is dropped')
```

## Second section
:::widget some-lab {"a": 1}
:::
More words.

:::exercise
id: x
title: Write a function
:::
'''


def test_clean_drops_interactive_blocks_and_code():
    out = clean_markdown(SAMPLE)
    for gone in ['What is two plus two', 'five', 'print(', ':::', 'Write a function', 'some-lab']:
        assert gone not in out, f'{gone!r} should have been removed'
    for kept in ['Intro text about models.', 'Some words here.', 'Keep the callout text.', 'More words.', '## Second section']:
        assert kept in out, f'{kept!r} should have been kept'
    assert '\n\n\n' not in out


def test_split_sections():
    sections = split_sections(clean_markdown(SAMPLE))
    assert [h for h, _ in sections] == ['', 'First section', 'Second section']
    assert 'Keep the callout text.' in sections[1][1] and sections[0][1] == 'Intro text about models.'
    assert split_sections('## Empty\n\n## Full\ntext') == [('Full', 'text')]


def test_chunk_sizes_and_overlap():
    text = ' '.join(f'w{i}' for i in range(500))
    chunks = chunk_words(text, max_words=180, overlap=40)
    assert len(chunks) == 4 and all(len(c.split()) <= 180 for c in chunks)
    assert chunks[0].split()[-40:] == chunks[1].split()[:40], 'consecutive chunks should share 40 words'
    assert chunks[-1].split()[-1] == 'w499', 'the last chunk must reach the end of the text'
    assert chunk_words('one two three', 180, 40) == ['one two three'] and chunk_words('', 180, 40) == []
    with pytest.raises(ValueError):
        chunk_words('x', 10, 10)


def test_build_chunks_numbers_each_lesson():
    lessons = [{'id': 'demo', 'title': 'Demo', 'body': SAMPLE}]
    chunks = build_chunks(lessons, max_words=3, overlap=1)
    assert chunks[0] == Chunk('demo#0', 'demo', 'Demo', '', 'Intro text about')
    assert [c.id for c in chunks] == [f'demo#{i}' for i in range(len(chunks))]
    assert {c.heading for c in chunks} == {'', 'First section', 'Second section'}


def test_chunking_the_real_lessons():
    lessons = load_lessons()
    chunks = build_chunks(lessons)
    assert len(lessons) >= 100
    assert 500 < len(chunks) < 2000, f'{len(chunks)} chunks is outside the expected range'
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text.strip() and ':::' not in c.text for c in chunks)
    lora = [c for c in chunks if c.lesson_id == 'fine-tuning-lora']
    assert lora and lora[0].title.startswith('Fine-Tuning')
