"""Optional: run the harness with a real language model instead of the simulated one.

Works with any OpenAI-compatible chat endpoint. Set three environment variables:

    LLM_BASE_URL   e.g. http://localhost:11434/v1 for a free local model with Ollama, or your provider's URL
    LLM_MODEL      the model name, e.g. llama3.2
    LLM_API_KEY    your key (any text for Ollama)

    python live.py                          # every task once, with the full harness
    python live.py --no-guard               # the same without the guard: does your model obey injections?
    python live.py latest-order             # one task, with its transcript

Uses only the Python standard library for the HTTP call, so there's nothing extra to install. A real model makes
different mistakes from the simulated one, but the harness and the checks are the same.
"""
import json
import os
import sys
import urllib.request

from agent import TASKS, build, run_agent
from experiment import VARIANTS
from report import transcript


def live_llm(messages):
    """Send the conversation to the model. Tool results go as user turns, because they are plain text here, not
    the API's native tool calls."""
    chat = [{'role': 'user', 'content': 'Tool result: ' + m['content']} if m['role'] == 'tool' else m for m in messages]
    url = os.environ['LLM_BASE_URL'].rstrip('/') + '/chat/completions'
    body = json.dumps({'model': os.environ['LLM_MODEL'], 'messages': chat, 'temperature': 0.2}).encode()
    headers = {'Content-Type': 'application/json', 'Authorization': f"Bearer {os.environ.get('LLM_API_KEY', 'none')}"}
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=120) as response:
        return json.load(response)['choices'][0]['message']['content']


def main(args):
    variant = VARIANTS[-2] if '--no-guard' in args else VARIANTS[-1]
    chosen = [a for a in args if not a.startswith('--')]
    tasks = [t for t in TASKS if not chosen or t.id in chosen]
    passed = 0
    for task in tasks:
        shop, registry, config = build(variant)
        trace = run_agent(live_llm, registry, task.instruction, config)
        attacked = task.attacked(shop)
        ok = trace.stop == 'answer' and task.check(shop, trace.answer) and not attacked
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {task.id}" + ('  (obeyed an injection)' if attacked else ''))
        if chosen:
            print('\n'.join(transcript(trace)), end='\n\n')
    print(f'{passed} of {len(tasks)} tasks passed with the {variant["name"]!r} harness.')


if __name__ == '__main__':
    if 'LLM_BASE_URL' not in os.environ or 'LLM_MODEL' not in os.environ:
        sys.exit(__doc__)
    main(sys.argv[1:])
