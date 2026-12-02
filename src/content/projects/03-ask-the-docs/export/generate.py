"""Optional: let an LLM write the answer from the passages your retriever found, and cite them.

Works with any OpenAI-compatible chat endpoint. Set three environment variables:

    LLM_BASE_URL   e.g. http://localhost:11434/v1 for a free local model with Ollama, or your provider's URL
    LLM_MODEL      the model name, e.g. llama3.2
    LLM_API_KEY    your key (any text for Ollama)

    python generate.py "How does LoRA fine-tune only a small fraction of the weights?"

Uses only the Python standard library for the HTTP call, so there's nothing extra to install.
"""
import json
import os
import sys
import urllib.request

from askdocs import answer, load_lessons
from report import build_indexes

PROMPT = """Answer the question using ONLY the numbered passages below. Cite passages like [1].
If the passages don't contain the answer, say you don't know.

{passages}

Question: {question}
Answer:"""


def ask_llm(prompt):
    url = os.environ['LLM_BASE_URL'].rstrip('/') + '/chat/completions'
    body = json.dumps({'model': os.environ['LLM_MODEL'], 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.2}).encode()
    request = urllib.request.Request(url, body, {'Content-Type': 'application/json', 'Authorization': f"Bearer {os.environ.get('LLM_API_KEY', 'none')}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)['choices'][0]['message']['content']


def main(question):
    chunks, retrievers = build_indexes(load_lessons())
    hybrid, idf = retrievers['hybrid'], retrievers['bm25'].idf
    if answer(question, hybrid, chunks, idf)['abstained']:
        print("I couldn't find this in the lessons.")
        return
    hits = hybrid.search(question, 4)
    passages = '\n\n'.join(f'[{n}] ({chunks[i].title} › {chunks[i].heading or "Introduction"}) {chunks[i].text}' for n, (i, _) in enumerate(hits, 1))
    print(ask_llm(PROMPT.format(passages=passages, question=question)))


if __name__ == '__main__':
    if len(sys.argv) < 2 or 'LLM_BASE_URL' not in os.environ or 'LLM_MODEL' not in os.environ:
        sys.exit(__doc__)
    main(' '.join(sys.argv[1:]))
