import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { expandDisplayMath, rehypeFormulaPunctuation } from '../src/lib/markdown';

const render = (src: string) => renderToStaticMarkup(createElement(ReactMarkdown, { remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex, rehypeFormulaPunctuation] }, expandDisplayMath(src)));
const displays = (html: string) => html.split('katex-display').length - 1;

describe('expandDisplayMath', () => {
  it('turns one-line $$ equations into display math', () => {
    expect(displays(render('Intro\n$$x^2$$\nmore text'))).toBe(1);
    expect(displays(render('$$a$$\n$$b$$'))).toBe(2);
  });

  it('keeps an equation that runs over several lines whole, and the text after it', () => {
    const html = render('Intro\n$$\\begin{aligned}\na &= b \\\\\n&= c\n\\end{aligned}$$\nThe text after it.\n\n$$\nx\n$$');
    expect(displays(html)).toBe(2);
    expect(html).toContain('<p>The text after it.</p>');
    expect(html).not.toContain('katex-error');
    // One that is never closed is left as it was, instead of reading on to the end of the text.
    expect(expandDisplayMath('$$a\n\nMore text$$')).toBe('$$a\n\nMore text$$');
  });

  it('leaves inline math, code fences and multi-equation lines alone', () => {
    expect(displays(render('Inline $x$ and $$y$$ in a sentence.'))).toBe(0);
    expect(expandDisplayMath('```\n$$not math$$\n```')).toBe('```\n$$not math$$\n```');
    expect(expandDisplayMath('$$a$$ and $$b$$')).toBe('$$a$$ and $$b$$');
    expect(expandDisplayMath('no math here')).toBe('no math here');
  });

  it('keeps equations inside list items', () => {
    const html = render('1. First\n\n   $$x = 1$$\n\n2. Second');
    expect(displays(html)).toBe(1);
    expect(html.match(/<ol/g)?.length).toBe(1);
  });
});

describe('rehypeFormulaPunctuation', () => {
  /** What a reader sees: the drawn boxes as #, and the parts that don't break in <>. */
  const shown = (src: string) => {
    type Node = { type: string; value?: string; properties?: { className?: string[] }; children?: Node[] };
    const text = (n: Node): string => {
      const cls = n.properties?.className ?? [];
      if (cls.includes('katex-mathml')) return '';
      if (cls.includes('katex-base')) return '#';
      const inner = n.type === 'text' ? n.value! : (n.children ?? []).map(text).join('');
      return cls.includes('whitespace-nowrap') ? `<${inner}>` : inner;
    };
    let out = '';
    const look = () => (tree: Node) => void (out = text(tree));
    renderToStaticMarkup(createElement(ReactMarkdown, { remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex, rehypeFormulaPunctuation, look] }, expandDisplayMath(src)));
    return out;
  };

  it('keeps punctuation with the formula it touches, and leaves other formulas alone', () => {
    expect(shown('Plotted against $n$.')).toBe('Plotted against <#.>');
    expect(shown('Plotted against $n$ here')).toBe('Plotted against # here');
    expect(shown('A width ($n$), the $i$-th row and an $n$-dimensional space')).toBe('A width <(#),> the <#-th> row and an <#->dimensional space');
  });

  it('still lets a long formula break between its boxes', () => {
    expect(shown('So $a + b = c$.')).toBe('So ##<#.>');
    expect(shown('Then ($a + b = c$) and ($a = b$ or so)')).toBe('Then <(#>#<#)> and <(#># or so)');
  });

  it('leaves display formulas alone, and the version for screen readers whole', () => {
    expect(shown('$$a + b = c$$').trim()).toBe('###');
    expect(render('So ($a + b = c$).').match(/<annotation/g)).toHaveLength(1);
  });
});

describe('formula styles', () => {
  // rehype-katex once brought its own, older KaTeX. It draws formulas with class names that the stylesheet in
  // src/main.tsx no longer had, so every small index came out full size and nothing else looked broken.
  const css = readFileSync('node_modules/katex/dist/katex.min.css', 'utf8');

  it('draws formulas with the KaTeX version whose stylesheet the app loads', () => {
    const html = render('$x_i^2$');
    const sizing = /class="(\S+) reset-size6 size3/.exec(html)?.[1];
    expect(sizing, 'the class that makes an index small').toBeTruthy();
    expect(css).toContain(`.${sizing}.reset-size6.size3`);
    const base = /class="(\S*base)"/.exec(html)?.[1];
    expect(css).toContain(`.katex .${base}{`);
  });

  it('installs a single copy of KaTeX', () => {
    const lock = JSON.parse(readFileSync('package-lock.json', 'utf8')) as { packages: Record<string, unknown> };
    expect(Object.keys(lock.packages).filter((name) => name.endsWith('node_modules/katex'))).toEqual(['node_modules/katex']);
  });
});
