import { useId, type InputHTMLAttributes, type ReactNode } from 'react';
import { cn } from '@/lib/util';

/** What numeric answer boxes accept (see lib/expr.ts). */
export const ANSWER_HINT = 'Decimals, fractions and expressions all work, e.g. 0.25, 1/4, 2^10 or e^-1.';

/**
 * A one-line box for a numeric answer, with a tip about what to type underneath. Inside the box, the tip was cut
 * off on phones and disappeared as soon as you typed. The box fills a phone's width and moves the button below it
 * when they don't fit side by side.
 */
export function AnswerInput({
  hint = ANSWER_HINT,
  action,
  mark,
  className,
  ...rest
}: InputHTMLAttributes<HTMLInputElement> & { hint?: string | null; action?: ReactNode; /** Colours the box once it has been marked. */ mark?: 'right' | 'wrong' }) {
  const hintId = useId();
  return (
    <div>
      <div className="flex flex-wrap items-center gap-3">
        <input
          type="text"
          placeholder="Your answer"
          autoComplete="off"
          autoCorrect="off"
          autoCapitalize="off"
          spellCheck={false}
          enterKeyHint="done"
          aria-describedby={hint ? hintId : undefined}
          {...rest}
          className={cn(
            'tabular min-w-0 flex-[1_1_12rem] rounded-xl border bg-surface-2 font-mono text-ink outline-none placeholder:text-faint focus:border-brand sm:max-w-xs',
            mark === 'right' ? 'border-emerald-400/60' : mark === 'wrong' ? 'border-rose-400/60' : 'border-line',
            className,
          )}
        />
        {action}
      </div>
      {hint && (
        <p id={hintId} className="mt-2 text-xs text-muted">
          {hint}
        </p>
      )}
    </div>
  );
}
