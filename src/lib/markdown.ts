/**
 * remark-math (v6) renders display math only when the `$$` fences sit on their own lines; a
 * one-line `$$ … $$` is parsed as *inline* math. Lessons are written with one-line display
 * equations, so rewrite those (outside fenced code) into fence form before rendering. The line's
 * indentation is kept so equations inside list items stay inside them.
 */
export function expandDisplayMath(src: string): string {
  if (!src.includes('$$')) return src;
  const out: string[] = [];
  let fence: string | null = null;
  for (const line of src.split('\n')) {
    const code = /^\s*(`{3,}|~{3,})/.exec(line);
    if (code) {
      if (fence === null) fence = code[1][0];
      else if (code[1][0] === fence) fence = null;
      out.push(line);
      continue;
    }
    const m = fence === null ? /^(\s*)\$\$(.+)\$\$\s*$/.exec(line) : null;
    if (m && !m[2].includes('$$') && m[2].trim()) {
      const indent = m[1];
      out.push('', `${indent}$$`, `${indent}${m[2].trim()}`, `${indent}$$`, '');
    } else {
      out.push(line);
    }
  }
  return out.join('\n');
}
