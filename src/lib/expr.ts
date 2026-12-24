/**
 * A tiny, safe arithmetic evaluator for numeric answers (no eval).
 * Supports: numbers (incl. 1e-3), + - * / ^, parentheses, unary minus,
 * constants pi, e and functions sqrt, ln, log (base 10), log2, exp, abs.
 * Ignores thousands separators and a trailing % sign.
 *   evaluate("1/6") -> 0.1666...   evaluate("2^10") -> 1024   evaluate("e^-1") -> 0.3678...
 */

type Token = { t: 'num'; v: number } | { t: 'id'; v: string } | { t: 'op'; v: string };

const FUNCS: Record<string, (x: number) => number> = {
  sqrt: Math.sqrt,
  ln: Math.log,
  log: Math.log10,
  log10: Math.log10,
  log2: Math.log2,
  exp: Math.exp,
  abs: Math.abs,
  sin: Math.sin,
  cos: Math.cos,
};
const CONSTS: Record<string, number> = { pi: Math.PI, e: Math.E };

function tokenize(src: string): Token[] {
  const s = src
    .trim()
    .replace(/,(?=\d{3}\b)/g, '')
    .replace(/%\s*$/, '')
    .replace(/[×·]/g, '*')
    .replace(/÷/g, '/')
    .replace(/−/g, '-')
    .replace(/π/g, 'pi')
    .replace(/√/g, 'sqrt');
  const out: Token[] = [];
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if (/[0-9.]/.test(ch)) {
      const m = s.slice(i).match(/^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?/i);
      if (!m) throw new Error('Bad number');
      out.push({ t: 'num', v: parseFloat(m[0]) });
      i += m[0].length;
      continue;
    }
    if (/[a-z]/i.test(ch)) {
      const m = s.slice(i).match(/^[a-z][a-z0-9]*/i)!;
      out.push({ t: 'id', v: m[0].toLowerCase() });
      i += m[0].length;
      continue;
    }
    if ('+-*/^()'.includes(ch)) {
      out.push({ t: 'op', v: ch });
      i++;
      continue;
    }
    if (ch === '*' && s[i + 1] === '*') {
      out.push({ t: 'op', v: '^' });
      i += 2;
      continue;
    }
    throw new Error(`Unexpected "${ch}"`);
  }
  return out;
}

export function evaluate(src: string): number {
  const tokens = tokenize(src.replace(/\*\*/g, '^'));
  let pos = 0;
  const peek = () => tokens[pos];
  const eat = (v?: string) => {
    const tok = tokens[pos];
    if (!tok || (v !== undefined && !(tok.t === 'op' && tok.v === v))) throw new Error('Syntax error');
    pos++;
    return tok;
  };

  // expr := term (('+'|'-') term)*
  function expr(): number {
    let v = term();
    for (;;) {
      const tok = peek();
      if (tok?.t === 'op' && (tok.v === '+' || tok.v === '-')) {
        pos++;
        const rhs = term();
        v = tok.v === '+' ? v + rhs : v - rhs;
      } else return v;
    }
  }
  // term := unary (('*'|'/') unary | implicit-multiplication)*
  function term(): number {
    let v = unary();
    for (;;) {
      const tok = peek();
      if (tok?.t === 'op' && (tok.v === '*' || tok.v === '/')) {
        pos++;
        const rhs = unary();
        v = tok.v === '*' ? v * rhs : v / rhs;
      } else if (tok && (tok.t === 'id' || tok.t === 'num' || (tok.t === 'op' && tok.v === '('))) {
        v *= unary(); // e.g. "2pi", "3(1+2)"
      } else return v;
    }
  }
  // unary := ('-'|'+') unary | power
  function unary(): number {
    const tok = peek();
    if (tok?.t === 'op' && (tok.v === '-' || tok.v === '+')) {
      pos++;
      const v = unary();
      return tok.v === '-' ? -v : v;
    }
    return power();
  }
  // power := atom ('^' unary)?   (right associative)
  function power(): number {
    const base = atom();
    const tok = peek();
    if (tok?.t === 'op' && tok.v === '^') {
      pos++;
      return Math.pow(base, unary());
    }
    return base;
  }
  function atom(): number {
    const tok = peek();
    if (!tok) throw new Error('Unexpected end');
    if (tok.t === 'num') {
      pos++;
      return tok.v;
    }
    if (tok.t === 'id') {
      pos++;
      if (tok.v in FUNCS) {
        const next = peek();
        if (next?.t === 'op' && next.v === '(') {
          eat('(');
          const v = expr();
          eat(')');
          return FUNCS[tok.v](v);
        }
        return FUNCS[tok.v](power());
      }
      if (tok.v in CONSTS) return CONSTS[tok.v];
      throw new Error(`Unknown name "${tok.v}"`);
    }
    if (tok.t === 'op' && tok.v === '(') {
      eat('(');
      const v = expr();
      eat(')');
      return v;
    }
    throw new Error('Syntax error');
  }

  if (!tokens.length) throw new Error('Empty');
  const value = expr();
  if (pos !== tokens.length) throw new Error('Syntax error');
  return value;
}

/** Whether this device writes decimals with a comma. An iPhone's number pad then has no key for a point. */
const DECIMAL_COMMA = (1.5).toLocaleString().includes(',');

/**
 * Reads a typed answer, or returns null while it isn't one. "0,25" can only mean 0.25, and so can any comma that
 * isn't followed by three digits. "1,250" means 1250, unless the device writes decimals with a comma.
 */
export function tryEvaluate(src: string, decimalComma = DECIMAL_COMMA): number | null {
  try {
    const v = evaluate(
      src.replace(/(^|[^\d.,])(\d+),(\d+)(?![\d.,])/g, (all, before: string, whole: string, part: string) =>
        decimalComma || /^0+$/.test(whole) || part.length !== 3 ? `${before}${whole}.${part}` : all,
      ),
    );
    return Number.isFinite(v) ? v : null;
  } catch {
    return null;
  }
}

export interface Tolerance {
  abs?: number;
  rel?: number;
}

export const DEFAULT_TOLERANCE: Tolerance = { rel: 0.005, abs: 1e-9 };

export function isClose(value: number, target: number, tol: Tolerance = DEFAULT_TOLERANCE): boolean {
  const diff = Math.abs(value - target);
  if (tol.abs !== undefined && diff <= tol.abs) return true;
  if (tol.rel !== undefined && diff <= tol.rel * Math.abs(target)) return true;
  return diff === 0;
}
