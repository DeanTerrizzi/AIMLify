import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { Check, NotebookPen, StickyNote } from 'lucide-react';
import { useProgress } from '@/store/progress';
import { Button } from './ui';

/** "My notes" on a lesson: a plain text box that saves itself, kept with the learner's progress and backups. */
export function LessonNotes({ lessonId }: { lessonId: string }) {
  const saved = useProgress((s) => s.notes[lessonId]?.text ?? '');
  const setNote = useProgress((s) => s.setNote);
  const [open, setOpen] = useState(Boolean(saved));
  const [text, setText] = useState(saved);
  const [status, setStatus] = useState<'idle' | 'saving' | 'saved'>('idle');
  const area = useRef<HTMLTextAreaElement>(null);

  // A different lesson (same component instance) starts from its own note.
  useEffect(() => {
    const current = useProgress.getState().notes[lessonId]?.text ?? '';
    setText(current);
    setOpen(Boolean(current));
    setStatus('idle');
  }, [lessonId]);

  useEffect(() => {
    if (text === (useProgress.getState().notes[lessonId]?.text ?? '')) return;
    setStatus('saving');
    const t = setTimeout(() => {
      setNote(lessonId, text);
      setStatus('saved');
    }, 500);
    return () => clearTimeout(t);
  }, [text, lessonId, setNote]);

  // Grow with the text, up to a comfortable height.
  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(480, Math.max(120, el.scrollHeight + 2))}px`;
  }, [text, open]);

  if (!open)
    return (
      <div className="mt-12 flex flex-wrap items-center gap-3 rounded-2xl border border-dashed border-line-strong px-4 py-3">
        <StickyNote className="h-5 w-5 text-faint" />
        <span className="min-w-0 flex-1 text-sm text-muted">Writing a few lines in your own words is one of the best ways to remember a lesson.</span>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => {
            setOpen(true);
            setTimeout(() => area.current?.focus(), 0);
          }}
        >
          <NotebookPen className="h-4 w-4" /> Add a note
        </Button>
      </div>
    );

  return (
    <div className="mt-12 rounded-2xl border border-line bg-surface p-4" data-am="notes">
      <div className="mb-2 flex items-center gap-2">
        <StickyNote className="h-4 w-4 text-amber-500" />
        <span className="text-sm font-bold text-ink">My notes</span>
        <span className="text-xs text-faint" aria-live="polite">
          {status === 'saving' ? 'Saving…' : status === 'saved' ? (
            <span className="inline-flex items-center gap-1">
              <Check className="h-3 w-3" /> Saved
            </span>
          ) : null}
        </span>
        <Link to="/notes" className="ml-auto text-xs font-semibold text-brand-ink hover:underline">
          All my notes
        </Link>
      </div>
      <textarea
        ref={area}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Key ideas, a formula to remember, a question to come back to… Markdown and $math$ work."
        aria-label="My notes for this lesson"
        className="w-full resize-none rounded-xl border border-line bg-surface-2 px-3.5 py-3 text-[0.95rem] leading-relaxed text-ink outline-none placeholder:text-faint focus:border-brand"
      />
      <div className="mt-1 text-xs text-faint">Notes stay on this device and travel with your progress backups.</div>
    </div>
  );
}
