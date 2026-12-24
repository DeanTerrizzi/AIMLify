import katex from 'katex';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { expandDisplayMath } from '../src/lib/markdown';
import { KATEX_MACROS_PLAIN } from './katex-macros';

interface Node {
  type: string;
  value?: string;
  meta?: string | null;
  children?: Node[];
  position?: { start: { offset?: number }; end: { offset?: number } };
}

/** The Markdown tree of a text, read exactly as the Markdown component in the app reads it. */
function parse(src: string): Node {
  let tree: Node = { type: 'root' };
  ReactMarkdown({ children: src, remarkPlugins: [remarkGfm, remarkMath, () => (root: Node) => void (tree = structuredClone(root))] });
  return tree;
}

const nodes = (n: Node): Node[] => [n, ...(n.children ?? []).flatMap(nodes)];

/** Whether KaTeX can draw an expression with the app's macros. Returns its complaint, or null. */
export function katexError(expr: string, display = false): string | null {
  try {
    katex.renderToString(expr, { throwOnError: true, strict: 'ignore', displayMode: display, macros: { ...KATEX_MACROS_PLAIN } });
    return null;
  } catch (e) {
    return (e as Error).message.split('\n')[0];
  }
}

/** Words outside \text{…} and friends: what "$4 a month, about $50 a year" looks like when it is taken for a formula. */
function readsLikeProse(expr: string): boolean {
  const bare = expr
    .replace(/\\(text\w*|operatorname\*?|math\w+|label|tag|begin|end)\s*\{[^{}]*\}/g, ' ')
    .replace(/\\[a-zA-Z]+/g, ' ');
  return /[A-Za-z]{3,}[\s,;:.]+[A-Za-z]{3,}/.test(bare);
}

/** Everything wrong with the formulas in a Markdown text, as the app would show them. */
export function formulaProblems(text: string): string[] {
  const src = expandDisplayMath(text);
  const problems: string[] = [];
  for (const n of nodes(parse(src))) {
    if (n.type === 'math' || n.type === 'inlineMath') {
      const expr = n.value ?? '';
      const short = `"${expr.replace(/\s+/g, ' ').slice(0, 80)}"`;
      const error = katexError(expr, n.type === 'math');
      if (error) problems.push(`${error} in ${short}`);
      if (n.meta) problems.push(`the formula starts on the line of its $$ and loses "${n.meta}"`);
      if (readsLikeProse(expr)) problems.push(`${short} looks like a sentence; write a plain dollar sign as \\$`);
    } else if (n.type === 'text') {
      const raw = src.slice(n.position?.start.offset, n.position?.end.offset);
      if (/(^|[^\\])\$/.test(raw)) problems.push(`a dollar sign that isn't part of a formula; write it as \\$: "${raw.slice(0, 80)}"`);
      if (/\\[a-zA-Z]{2,}/.test(raw)) problems.push(`a formula shown as plain text: "${raw.slice(0, 80)}"`);
    }
  }
  return problems;
}
