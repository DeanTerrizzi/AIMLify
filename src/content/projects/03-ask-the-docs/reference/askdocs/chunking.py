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
    out, skipping, fenced = [], False, False
    for line in body.split('\n'):
        stripped = line.strip()
        if skipping:
            skipping = stripped != ':::'
            continue
        if stripped.startswith('```') or stripped.startswith('~~~'):
            fenced = not fenced
            continue
        if fenced:
            continue
        directive = re.match(r'^:::(\w+)', stripped)
        if directive:
            skipping = directive.group(1) in DROPPED_BLOCKS
            continue  # the opening line of a kept block (callout, reveal) carries no text
        if stripped == ':::':
            continue
        out.append(line)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()


def split_sections(body):
    """[(heading, text)] split at '## ' headings. Text before the first heading has heading ''."""
    sections, heading, lines = [], '', []

    def close():
        text = '\n'.join(lines).strip()
        if text:
            sections.append((heading, text))

    for line in body.split('\n'):
        match = re.match(r'^##\s+(.+)$', line)
        if match:
            close()
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    close()
    return sections


def chunk_words(text, max_words=180, overlap=40):
    """Windows of at most `max_words` words; consecutive windows share `overlap` words."""
    if overlap >= max_words:
        raise ValueError('overlap must be smaller than max_words')
    words = text.split()
    if len(words) <= max_words:
        return [' '.join(words)] if words else []
    chunks, step = [], max_words - overlap
    for start in range(0, len(words), step):
        chunks.append(' '.join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def build_chunks(lessons, max_words=180, overlap=40):
    """Clean every lesson, split it into sections, and window each section into chunks."""
    chunks = []
    for lesson in lessons:
        n = 0
        for heading, text in split_sections(clean_markdown(lesson['body'])):
            for piece in chunk_words(text, max_words, overlap):
                chunks.append(Chunk(f"{lesson['id']}#{n}", lesson['id'], lesson['title'], heading, piece))
                n += 1
    return chunks
