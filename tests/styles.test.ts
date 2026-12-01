/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

// Read the file directly: Vitest turns CSS imports (even ?raw) into empty strings.
const css = readFileSync(new URL('../src/styles/index.css', import.meta.url), 'utf8');

/** Selectors of rules written at the top level of the stylesheet, i.e. outside any @layer or @media block. */
function topLevelSelectors(source: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let start = 0;
  const text = source.replace(/\/\*[\s\S]*?\*\//g, '');
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '{') {
      if (depth === 0) out.push(text.slice(start, i).trim());
      depth++;
    } else if (text[i] === '}') {
      depth--;
      if (depth === 0) start = i + 1;
    } else if (text[i] === ';' && depth === 0) start = i + 1;
  }
  return out;
}

describe('stylesheet', () => {
  it('is read in full', () => {
    expect(css.length).toBeGreaterThan(1000);
  });

  it('keeps component classes inside a cascade layer, so utilities can override them', () => {
    // Unlayered rules beat every Tailwind utility: `card border-brand ring-2` would show no highlight.
    const unlayered = topLevelSelectors(css).filter((sel) => /(^|[\s,])\.(card|tabular|text-gradient|bg-brand-gradient|shimmer)\b/.test(sel));
    expect(unlayered).toEqual([]);
  });
});
