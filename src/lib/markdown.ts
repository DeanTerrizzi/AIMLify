/**
 * remark-math (v6) renders display math only when the `$$` fences sit on their own lines. A one-line `$$ … $$`
 * is parsed as *inline* math, and in one that runs over several lines the text after the opening `$$` is taken
 * for a label, so the formula loses its start and swallows everything below it. Lessons are written with both,
 * so rewrite those (outside fenced code) into fence form before rendering. The first line's indentation is kept
 * so equations inside list items stay inside them.
 */
export function expandDisplayMath(src: string): string {
  if (!src.includes('$$')) return src;
  const lines = src.split('\n');
  const out: string[] = [];
  let fence: string | null = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const code = /^\s*(`{3,}|~{3,})/.exec(line);
    if (code) {
      if (fence === null) fence = code[1][0];
      else if (code[1][0] === fence) fence = null;
      out.push(line);
      continue;
    }
    const open = fence === null ? /^(\s*)\$\$(.*)$/.exec(line) : null;
    const end = open ? closingLine(lines, i) : -1;
    if (open && end >= 0) {
      const body = [open[2], ...lines.slice(i + 1, end + 1)].join('\n').trimEnd().slice(0, -2).trim();
      out.push('', `${open[1]}$$`, ...body.split('\n').map((l) => open[1] + l.trim()), `${open[1]}$$`, '');
      i = end;
    } else {
      out.push(line);
    }
  }
  return out.join('\n');
}

/** The line on which the display formula that opens at `start` closes, or -1 if that isn't a formula of its own. */
function closingLine(lines: string[], start: number): number {
  let text = lines[start].trim().slice(2);
  for (let i = start; i < lines.length; i++) {
    if (i > start) text = lines[i];
    if (i > start && !text.trim()) return -1; // a blank line: the formula was never closed
    const at = text.indexOf('$$');
    if (at < 0) continue;
    // `$$a$$ and $$b$$` is a sentence, and `$$$$` is nothing at all.
    return text.slice(at + 2).trim() || (i === start && !text.slice(0, at).trim()) ? -1 : i;
  }
  return -1;
}

/** A node of the HTML tree that the Markdown component's plugins work on; just the parts used here. */
interface HtmlNode {
  type: string;
  tagName?: string;
  value?: string;
  properties?: Record<string, unknown>;
  children?: HtmlNode[];
}

const hasClass = (n: HtmlNode, name: string) => Array.isArray(n.properties?.className) && n.properties.className.includes(name);
const element = (tagName: string, properties: Record<string, unknown>, children: HtmlNode[]): HtmlNode => ({ type: 'element', tagName, properties, children });

/**
 * Rehype plugin, to run after rehype-katex: keeps punctuation with the formula it touches. A formula is made of
 * boxes, and browsers may start a new line on either side of a box, so "plotted against $n$." could leave the full
 * stop alone at the start of the next line. This puts the formula's last box and the punctuation (or short ending,
 * as in "$i$-th") after it in a span that doesn't break, and does the same for an opening bracket or quote and the
 * first box. A long formula is split into parts for this, so that it can still break between its boxes.
 */
export function rehypeFormulaPunctuation() {
  const visit = (parent: HtmlNode) => {
    parent.children = parent.children?.flatMap((node, i, siblings) => {
      if (hasClass(node, 'katex-display')) return [node];
      const drawn = hasClass(node, 'katex') ? node.children?.find((c) => hasClass(c, 'katex-html')) : undefined;
      const boxes = drawn?.children ?? [];
      if (!drawn || !boxes.length) {
        visit(node);
        return [node];
      }
      const before = siblings[i - 1];
      const after = siblings[i + 1];
      const head = before?.type === 'text' ? (/[([{“‘"']+$/.exec(before.value ?? '')?.[0] ?? '') : '';
      const next = after?.type === 'text' ? (/^\S+/.exec(after.value ?? '')?.[0] ?? '') : '';
      const tail = next.length <= 4 ? next : (/^[^\s\p{L}\p{N}]+/u.exec(next)?.[0] ?? '');
      if (head) before.value = before.value!.slice(0, -head.length);
      if (tail) after.value = after.value!.slice(tail.length);

      const text = (value: string): HtmlNode => ({ type: 'text', value });
      const together = (children: HtmlNode[]) => element('span', { className: ['whitespace-nowrap'] }, children);
      /** The formula with only some of its boxes. The first part also carries the version for screen readers. */
      const part = (from: number, to: number): HtmlNode => ({
        ...node,
        children: [...(from ? [] : node.children!.filter((c) => c !== drawn)), { ...drawn, children: boxes.slice(from, to) }],
      });
      const n = boxes.length;
      if (!head && !tail) return [node];
      if (n === 1) return [together([...(head ? [text(head)] : []), node, ...(tail ? [text(tail)] : [])])];
      const from = head ? 1 : 0;
      const to = tail ? n - 1 : n;
      return [
        ...(head ? [together([text(head), part(0, 1)])] : []),
        ...(from < to ? [part(from, to)] : []),
        ...(tail ? [together([part(n - 1, n), text(tail)])] : []),
      ];
    });
  };
  return visit;
}
