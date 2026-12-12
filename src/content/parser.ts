/**
 * Parsers for AIMLify's plain-text content formats.
 *
 * Lessons are Markdown with front matter and fenced directives:
 *
 *   :::quiz            one or more questions (see parseQuiz)
 *   :::widget <id>     an interactive lab, optional JSON props in the body
 *   :::callout <variant> [title]
 *   :::exercise        a Python coding exercise (see parseExercise)
 *   :::reveal [title]  a collapsible section (derivations, solutions)
 *   :::                closes a directive
 *
 * Problems and flashcards have their own small formats, documented in CONTRIBUTING.md.
 */
import { evaluate, type Tolerance } from '../lib/expr.ts';
import { hash, slugify } from '../lib/util.ts';
import type { Block, CalloutVariant, Choice, CodeExercise, ContentIssue, Deck, Flashcard, Problem, Question } from './types.ts';

export interface ParseContext {
  file: string;
  issues: ContentIssue[];
}

const CALLOUTS: CalloutVariant[] = ['tip', 'note', 'warning', 'key', 'interview', 'example', 'history', 'formula'];

export function parseFrontmatter(raw: string): { meta: Record<string, string>; body: string } {
  const text = raw.replace(/\r\n/g, '\n');
  if (!text.startsWith('---\n')) return { meta: {}, body: text };
  const end = text.indexOf('\n---', 3);
  if (end < 0) return { meta: {}, body: text };
  const header = text.slice(4, end);
  const rest = text.slice(end + 4);
  const body = rest.slice(rest.indexOf('\n') + 1);
  const meta: Record<string, string> = {};
  for (const line of header.split('\n')) {
    const m = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
    if (m) meta[m[1]] = m[2].trim().replace(/^(["'])(.*)\1$/, '$2');
  }
  return { meta, body };
}

const FENCE = /^\s{0,3}(`{3,}|~{3,})/;

/** Split a body into raw directive segments, respecting code fences. */
export function scanDirectives(body: string): Array<{ kind: 'md'; text: string } | { kind: 'directive'; name: string; arg: string; inner: string; line: number }> {
  const lines = body.split('\n');
  const out: Array<{ kind: 'md'; text: string } | { kind: 'directive'; name: string; arg: string; inner: string; line: number }> = [];
  let md: string[] = [];
  let fence: string | null = null;
  const flush = () => {
    const text = md.join('\n');
    if (text.trim()) out.push({ kind: 'md', text });
    md = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const f = line.match(FENCE);
    if (fence) {
      md.push(line);
      if (f && f[1][0] === fence && line.trim().replace(/[`~]/g, '') === '') fence = null;
      continue;
    }
    if (f) {
      fence = f[1][0];
      md.push(line);
      continue;
    }
    const d = line.match(/^:::\s*([a-zA-Z][\w-]*)\s*(.*)$/);
    if (d) {
      const inner: string[] = [];
      let innerFence: string | null = null;
      let j = i + 1;
      for (; j < lines.length; j++) {
        const l = lines[j];
        const lf = l.match(FENCE);
        if (innerFence) {
          if (lf && lf[1][0] === innerFence && l.trim().replace(/[`~]/g, '') === '') innerFence = null;
        } else if (lf) {
          innerFence = lf[1][0];
        } else if (l.trim() === ':::') {
          break;
        }
        inner.push(l);
      }
      flush();
      out.push({ kind: 'directive', name: d[1].toLowerCase(), arg: d[2].trim(), inner: inner.join('\n'), line: i + 1 });
      i = j;
      continue;
    }
    md.push(line);
  }
  flush();
  return out;
}

function parseAnswer(spec: string): { answer: number; answerText: string; tolerance?: Tolerance } {
  const [valuePart, tolPart] = spec.split('~').map((s) => s.trim());
  const answer = evaluate(valuePart);
  let tolerance: Tolerance | undefined;
  if (tolPart !== undefined && tolPart !== '') {
    if (tolPart.endsWith('%')) tolerance = { rel: parseFloat(tolPart) / 100 };
    else tolerance = { abs: parseFloat(tolPart) };
  }
  return { answer, answerText: valuePart, tolerance };
}

/**
 * Quiz format:
 *   Q: prompt (may continue on following lines)
 *   + correct choice          (several "+" lines => multi-select)
 *   - wrong choice
 *   = 1/6 ~ 0.001             numeric answer with optional tolerance (abs, or "1%" relative)
 *   H: optional hint
 *   E: explanation (may continue on following lines)
 */
export function parseQuiz(text: string, idPrefix: string, startIndex: number, ctx: ParseContext): Question[] {
  const questions: Question[] = [];
  type Draft = { prompt: string[]; choices: Choice[]; expl: string[]; hint: string[]; numeric?: ReturnType<typeof parseAnswer>; mode: 'prompt' | 'choices' | 'expl' | 'hint' };
  let cur: Draft | null = null;

  const finish = () => {
    if (!cur) return;
    const prompt = cur.prompt.join('\n').trim();
    const id = `${idPrefix}q${startIndex + questions.length + 1}`;
    const explanation = cur.expl.join('\n').trim() || undefined;
    const hint = cur.hint.join('\n').trim() || undefined;
    if (cur.numeric) {
      questions.push({ id, prompt, kind: 'numeric', choices: [], answer: cur.numeric.answer, answerText: cur.numeric.answerText, tolerance: cur.numeric.tolerance, explanation, hint });
    } else {
      const correct = cur.choices.filter((c) => c.correct).length;
      if (cur.choices.length < 2 || correct === 0) {
        ctx.issues.push({ file: ctx.file, message: `Question "${prompt.slice(0, 60)}" needs at least 2 choices and 1 correct answer` });
      }
      questions.push({ id, prompt, kind: correct > 1 ? 'multi' : 'single', choices: cur.choices, explanation, hint });
    }
    cur = null;
  };

  for (const raw of text.split('\n')) {
    const line = raw.replace(/\s+$/, '');
    if (/^Q:/.test(line)) {
      finish();
      cur = { prompt: [line.replace(/^Q:\s*/, '')], choices: [], expl: [], hint: [], mode: 'prompt' };
      continue;
    }
    if (!cur) continue;
    const c: Draft = cur;
    if (/^E:/.test(line)) {
      c.mode = 'expl';
      c.expl.push(line.replace(/^E:\s*/, ''));
      continue;
    }
    if (/^H:/.test(line)) {
      c.mode = 'hint';
      c.hint.push(line.replace(/^H:\s*/, ''));
      continue;
    }
    if (c.mode !== 'expl') {
      const choice = line.match(/^([+-])\s+(.*)$/);
      if (choice) {
        c.choices.push({ text: choice[2].trim(), correct: choice[1] === '+' });
        c.mode = 'choices';
        continue;
      }
      const num = line.match(/^=\s*(.+)$/);
      if (num) {
        try {
          c.numeric = parseAnswer(num[1]);
        } catch {
          ctx.issues.push({ file: ctx.file, message: `Bad numeric answer "${num[1]}"` });
        }
        c.mode = 'choices';
        continue;
      }
    }
    if (c.mode === 'prompt') c.prompt.push(line);
    else if (c.mode === 'expl') c.expl.push(line);
    else if (c.mode === 'hint') c.hint.push(line);
    else if (line.trim() && c.choices.length) c.choices[c.choices.length - 1].text += ` ${line.trim()}`;
  }
  finish();
  return questions;
}

/** Split "--- name" sections; text before the first section is a key: value header. */
function parseSections(text: string): { header: Record<string, string>; sections: Array<{ name: string; text: string }> } {
  const header: Record<string, string> = {};
  const sections: Array<{ name: string; text: string }> = [];
  let current: { name: string; lines: string[] } | null = null;
  for (const line of text.split('\n')) {
    const s = line.match(/^---\s*([a-z][\w-]*)\s*$/i);
    if (s) {
      if (current) sections.push({ name: current.name, text: current.lines.join('\n').replace(/^\n+|\s+$/g, '') });
      current = { name: s[1].toLowerCase(), lines: [] };
      continue;
    }
    if (current) current.lines.push(line);
    else {
      const m = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
      if (m) header[m[1].toLowerCase()] = m[2].trim();
    }
  }
  if (current) sections.push({ name: current.name, text: current.lines.join('\n').replace(/^\n+|\s+$/g, '') });
  return { header, sections };
}

export function parseExercise(text: string, fallbackId: string, ctx: ParseContext): CodeExercise {
  const { header, sections } = parseSections(text);
  const get = (name: string) => sections.find((s) => s.name === name)?.text ?? '';
  const lang = (header.lang ?? 'python').toLowerCase();
  if (lang !== 'python') ctx.issues.push({ file: ctx.file, message: `Exercise ${header.id || fallbackId} has unknown lang "${header.lang}"` });
  const ex: CodeExercise = {
    id: header.id || fallbackId,
    title: header.title || 'Coding exercise',
    lang: 'python',
    prompt: get('prompt'),
    starter: get('starter'),
    solution: get('solution'),
    tests: get('tests'),
    hint: get('hint') || undefined,
  };
  if (!ex.tests) ctx.issues.push({ file: ctx.file, message: `Exercise ${ex.id} has no tests` });
  if (!ex.solution) ctx.issues.push({ file: ctx.file, message: `Exercise ${ex.id} has no solution` });
  return ex;
}

export function parseBlocks(body: string, lessonId: string, ctx: ParseContext): Block[] {
  const blocks: Block[] = [];
  let questionCount = 0;
  let exerciseCount = 0;
  for (const seg of scanDirectives(body)) {
    if (seg.kind === 'md') {
      blocks.push({ type: 'md', text: seg.text.trim() });
      continue;
    }
    switch (seg.name) {
      case 'quiz': {
        const questions = parseQuiz(seg.inner, `${lessonId}:`, questionCount, ctx);
        questionCount += questions.length;
        blocks.push({ type: 'quiz', questions });
        break;
      }
      case 'widget': {
        const id = seg.arg.split(/\s+/)[0];
        let props: Record<string, unknown> = {};
        if (seg.inner.trim()) {
          try {
            props = JSON.parse(seg.inner);
          } catch {
            ctx.issues.push({ file: ctx.file, message: `Widget "${id}" (line ${seg.line}) has invalid JSON props` });
          }
        }
        blocks.push({ type: 'widget', id, props });
        break;
      }
      case 'callout': {
        const [variantRaw, ...titleParts] = seg.arg.split(/\s+/);
        const variant = (CALLOUTS.includes(variantRaw as CalloutVariant) ? variantRaw : 'note') as CalloutVariant;
        if (!CALLOUTS.includes(variantRaw as CalloutVariant)) ctx.issues.push({ file: ctx.file, message: `Unknown callout "${variantRaw}" (line ${seg.line})` });
        blocks.push({ type: 'callout', variant, title: titleParts.join(' ') || undefined, text: seg.inner.trim() });
        break;
      }
      case 'exercise': {
        exerciseCount++;
        blocks.push({ type: 'exercise', exercise: parseExercise(seg.inner, `${lessonId}:ex${exerciseCount}`, ctx) });
        break;
      }
      case 'reveal': {
        blocks.push({ type: 'reveal', title: seg.arg || 'Show more', text: seg.inner.trim() });
        break;
      }
      default:
        ctx.issues.push({ file: ctx.file, message: `Unknown directive ":::${seg.name}" (line ${seg.line})` });
        blocks.push({ type: 'md', text: seg.inner });
    }
  }
  return blocks;
}

export function headingId(text: string): string {
  return slugify(text.replace(/[*_`]/g, ''), 64) || 'section';
}

export function extractHeadings(blocks: Block[]): { id: string; text: string }[] {
  const out: { id: string; text: string }[] = [];
  for (const b of blocks) {
    if (b.type !== 'md') continue;
    let fence = false;
    for (const line of b.text.split('\n')) {
      if (FENCE.test(line)) fence = !fence;
      if (fence) continue;
      const m = line.match(/^##\s+(.+)$/);
      if (m) out.push({ id: headingId(m[1]), text: m[1].replace(/[*_`]/g, '').replace(/\$([^$]*)\$/g, '$1') });
    }
  }
  return out;
}

/**
 * Problems file: a sequence of `:::problem` directives. Each has a header
 * (id, title, difficulty 1-4, tags, answer, tolerance, source) followed by sections:
 * --- prompt, --- hint (repeatable), --- solution, --- choices (+/- lines).
 * Coding problems add --- starter, --- tests (hidden) and --- reference. AI-assisted coding problems use
 * --- assistant instead of --- starter: an "AI assistant's" plausible draft with bugs for the learner to fix.
 */
export function parseProblems(raw: string, topic: string, ctx: ParseContext): Problem[] {
  const { body } = parseFrontmatter(raw);
  const out: Problem[] = [];
  for (const seg of scanDirectives(body)) {
    if (seg.kind !== 'directive' || seg.name !== 'problem') continue;
    const { header, sections } = parseSections(seg.inner);
    const id = header.id;
    if (!id) {
      ctx.issues.push({ file: ctx.file, message: `Problem near line ${seg.line} has no id` });
      continue;
    }
    const difficulty = Math.min(4, Math.max(1, parseInt(header.difficulty ?? '2', 10) || 2)) as 1 | 2 | 3 | 4;
    const choices: Choice[] = [];
    const choiceText = sections.find((s) => s.name === 'choices')?.text;
    if (choiceText) {
      for (const line of choiceText.split('\n')) {
        const m = line.match(/^([+-])\s+(.*)$/);
        if (m) choices.push({ text: m[2].trim(), correct: m[1] === '+' });
      }
    }
    let kind: Problem['kind'] = 'open';
    let answer: number | undefined;
    let answerText: string | undefined;
    let tolerance: Tolerance | undefined;
    const assistant = sections.find((s) => s.name === 'assistant')?.text;
    const starter = assistant ?? sections.find((s) => s.name === 'starter')?.text;
    const tests = sections.find((s) => s.name === 'tests')?.text;
    let exercise: CodeExercise | undefined;
    if (starter !== undefined && tests) {
      kind = 'code';
      exercise = {
        id: `problem:${id}`,
        title: header.title ?? id,
        lang: 'python',
        prompt: '',
        starter,
        tests,
        solution: sections.find((s) => s.name === 'reference')?.text ?? '',
        hint: undefined,
      };
    } else if (choices.length) kind = 'choice';
    else if (header.answer && header.answer !== 'open') {
      try {
        const spec = header.tolerance ? `${header.answer} ~ ${header.tolerance}` : header.answer;
        ({ answer, answerText, tolerance } = parseAnswer(spec));
        kind = 'numeric';
      } catch {
        ctx.issues.push({ file: ctx.file, message: `Problem ${id}: bad answer "${header.answer}"` });
      }
    }
    const prompt = sections.find((s) => s.name === 'prompt')?.text ?? '';
    const solution = sections.find((s) => s.name === 'solution')?.text ?? '';
    if (!prompt) ctx.issues.push({ file: ctx.file, message: `Problem ${id} has no prompt` });
    if (!solution) ctx.issues.push({ file: ctx.file, message: `Problem ${id} has no solution` });
    out.push({
      id,
      title: header.title ?? id,
      topic: header.topic ?? topic,
      difficulty,
      tags: (header.tags ?? '').split(',').map((t) => t.trim()).filter(Boolean),
      kind,
      prompt,
      answer,
      answerText,
      tolerance,
      choices,
      hints: sections.filter((s) => s.name === 'hint').map((s) => s.text),
      solution,
      source: header.source,
      xp: [10, 20, 35, 50][difficulty - 1] + (kind === 'code' ? 10 : 0),
      added: header.added ?? '0.1.0',
      exercise,
      assisted: assistant !== undefined && kind === 'code' ? true : undefined,
    });
  }
  return out;
}

/**
 * Flashcard deck: front matter (id, title, description, icon) followed by
 *   Q: front text
 *   A: back text (may span lines until the next Q:)
 */
export function parseDeck(raw: string, fallbackId: string): { meta: Record<string, string>; cards: Flashcard[] } {
  const { meta, body } = parseFrontmatter(raw);
  const deckId = meta.id || fallbackId;
  const cards: Flashcard[] = [];
  let front: string[] = [];
  let back: string[] = [];
  let mode: 'none' | 'q' | 'a' = 'none';
  const finish = () => {
    if (front.length && back.length) {
      const f = front.join('\n').trim();
      cards.push({ id: `${deckId}:${slugify(f, 32)}-${hash(f).toString(36).slice(0, 4)}`, deckId, front: f, back: back.join('\n').trim() });
    }
    front = [];
    back = [];
  };
  for (const line of body.split('\n')) {
    if (/^Q:/.test(line)) {
      finish();
      front.push(line.replace(/^Q:\s*/, ''));
      mode = 'q';
    } else if (/^A:/.test(line)) {
      back.push(line.replace(/^A:\s*/, ''));
      mode = 'a';
    } else if (mode === 'q') front.push(line);
    else if (mode === 'a') back.push(line);
  }
  finish();
  return { meta, cards };
}

/** The id a numbered content file stands for: "./problems/17-causal.md" is "causal". */
function fileStem(path: string): string {
  return path.split('/').pop()!.replace(/\.md$/, '').replace(/^\d+-/, '');
}

/**
 * One problems file, parsed and checked. The content plugin (content-plugin.mts) runs this at build time,
 * so the app doesn't parse hundreds of problems on every start.
 */
export function parseProblemFile(path: string, raw: string): { problems: Problem[]; issues: ContentIssue[] } {
  const issues: ContentIssue[] = [];
  const problems = parseProblems(raw, fileStem(path), { file: path, issues });
  for (const p of problems) checkMath(`${p.prompt}\n\n${p.solution}`, `${path}#${p.id}`, issues);
  return { problems, issues };
}

/** One flashcard deck file, parsed (at build time, by the content plugin). */
export function parseDeckFile(path: string, raw: string): Deck {
  const fallbackId = fileStem(path);
  const { meta, cards } = parseDeck(raw, fallbackId);
  return { id: meta.id || fallbackId, title: meta.title ?? fallbackId, description: meta.description ?? '', icon: meta.icon ?? 'Layers', cards };
}

/** Rough check that inline math delimiters are balanced per paragraph (catches unescaped currency "$"). */
export function checkMath(text: string, file: string, issues: ContentIssue[]) {
  let fence = false;
  const paragraphs: string[] = [];
  let buf: string[] = [];
  for (const line of text.split('\n')) {
    if (FENCE.test(line)) {
      fence = !fence;
      continue;
    }
    if (fence) continue;
    if (!line.trim()) {
      paragraphs.push(buf.join('\n'));
      buf = [];
    } else buf.push(line);
  }
  paragraphs.push(buf.join('\n'));
  for (const p of paragraphs) {
    const stripped = p.replace(/\\\$/g, '').replace(/`[^`]*`/g, '');
    const count = (stripped.match(/\$/g) ?? []).length;
    if (count % 2 !== 0) issues.push({ file, message: `Unbalanced $ in: "${p.slice(0, 80).replace(/\n/g, ' ')}…"` });
  }
}
