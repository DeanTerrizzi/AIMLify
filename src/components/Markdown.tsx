import { memo, useMemo, useState, type ReactNode } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import { Check, Copy } from 'lucide-react';
import { headingId } from '@/content/parser';
import { expandDisplayMath } from '@/lib/markdown';
import { openExternal } from '@/lib/platform';
import { cn } from '@/lib/util';

export const KATEX_MACROS: Record<string, string> = {
  '\\E': '\\mathbb{E}',
  '\\Var': '\\operatorname{Var}',
  '\\Cov': '\\operatorname{Cov}',
  '\\Corr': '\\operatorname{Corr}',
  '\\R': '\\mathbb{R}',
  '\\Q': '\\mathbb{Q}',
  '\\Prob': '\\mathbb{P}',
  '\\d': '\\mathrm{d}',
  '\\1': '\\mathbf{1}',
};

const remarkPlugins = [remarkGfm, remarkMath];
const rehypePlugins = [
  [rehypeKatex, { throwOnError: false, strict: 'ignore', macros: KATEX_MACROS }],
  [rehypeHighlight, { detect: false }],
] as const;

function textOf(node: ReactNode): string {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(textOf).join('');
  if (typeof node === 'object' && 'props' in node) return textOf((node as { props: { children?: ReactNode } }).props.children);
  return '';
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false);
  const text = textOf(children);
  return (
    <div className="group relative">
      <pre>{children}</pre>
      <button
        type="button"
        className="absolute top-2.5 right-2.5 rounded-lg border border-line bg-surface p-1.5 text-muted opacity-0 transition-opacity group-hover:opacity-100 hover:text-ink pointer-coarse:opacity-100"
        onClick={() => {
          void navigator.clipboard?.writeText(text.replace(/\n$/, ''));
          setCopied(true);
          setTimeout(() => setCopied(false), 1400);
        }}
        aria-label="Copy code"
      >
        {copied ? <Check className="h-4 w-4 text-good" /> : <Copy className="h-4 w-4" />}
      </button>
    </div>
  );
}

const components: Components = {
  a: ({ href, children }) => (
    <a
      href={href}
      onClick={(e) => {
        if (href && /^https?:\/\//i.test(href)) {
          e.preventDefault();
          openExternal(href);
        }
      }}
    >
      {children}
    </a>
  ),
  h2: ({ children }) => <h2 id={headingId(textOf(children))}>{children}</h2>,
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  table: ({ children }) => (
    <div className="overflow-x-auto">
      <table>{children}</table>
    </div>
  ),
};

function MarkdownInner({ children, className, small, inline }: { children: string; className?: string; small?: boolean; inline?: boolean }) {
  const source = useMemo(() => (inline ? children : expandDisplayMath(children)), [children, inline]);
  return (
    <div className={cn('prose-am', small && 'prose-sm', className)}>
      <ReactMarkdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins as never} components={components}>
        {source}
      </ReactMarkdown>
    </div>
  );
}

export const Markdown = memo(MarkdownInner);

/** Inline markdown for short strings (choices, labels) without paragraph margins. */
export function InlineMarkdown({ children, className }: { children: string; className?: string }) {
  return (
    <Markdown small inline className={cn('[&_p]:m-0 [&_p]:inline', className)}>
      {children}
    </Markdown>
  );
}
