import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { expandDisplayMath } from '../src/lib/markdown';

const render = (src: string) => renderToStaticMarkup(createElement(ReactMarkdown, { remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] }, expandDisplayMath(src)));
const displays = (html: string) => html.split('katex-display').length - 1;

describe('expandDisplayMath', () => {
  it('turns one-line $$ equations into display math', () => {
    expect(displays(render('Intro\n$$x^2$$\nmore text'))).toBe(1);
    expect(displays(render('$$a$$\n$$b$$'))).toBe(2);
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
