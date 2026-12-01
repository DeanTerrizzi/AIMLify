// Mirror of KATEX_MACROS in src/components/Markdown.tsx (kept separate so tests don't import React).
export const KATEX_MACROS_PLAIN: Record<string, string> = {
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
