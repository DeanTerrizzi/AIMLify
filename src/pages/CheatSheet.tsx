import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, FileDown, LoaderCircle, Printer } from 'lucide-react';
import { DidNotLoad } from '@/components/ErrorBoundary';
import { Markdown } from '@/components/Markdown';
import { Button } from '@/components/ui';
import { moduleById, trackById } from '@/content';
import type { Lesson, LessonBody } from '@/content/types';
import { useLessonBodies } from '@/content/useLessonBody';
import { saveTextFile } from '@/lib/files';
import { isMobileApp } from '@/lib/platform';
import { cn } from '@/lib/util';
import { useUI } from '@/store/ui';
import { NotFound } from './NotFound';

export interface SheetSection {
  lessonId: string;
  title: string;
  summary: string;
  formulas: string[];
  keyPoints: { title?: string; text: string }[];
}

const FENCE = /^\s{0,3}(```|~~~)/;

/** Display formulas ($$…$$) outside code fences. */
export function displayFormulas(md: string): string[] {
  const kept: string[] = [];
  let fence = false;
  for (const line of md.split('\n')) {
    if (FENCE.test(line)) fence = !fence;
    else if (!fence) kept.push(line);
  }
  return [...kept.join('\n').matchAll(/\$\$([\s\S]+?)\$\$/g)].map((m) => m[1].trim()).filter(Boolean);
}

/** The cheat sheet of one lesson: its summary, every display formula and its key-idea and formula callouts. */
export function sheetFor(lesson: Lesson, body: LessonBody): SheetSection {
  const formulas: string[] = [];
  const keyPoints: SheetSection['keyPoints'] = [];
  for (const b of body.blocks) {
    if (b.type === 'md') formulas.push(...displayFormulas(b.text));
    if (b.type === 'callout' && (b.variant === 'key' || b.variant === 'formula')) keyPoints.push({ title: b.title, text: b.text });
  }
  return { lessonId: lesson.id, title: lesson.title, summary: lesson.summary, formulas: [...new Set(formulas)], keyPoints };
}

export function sheetToMarkdown(title: string, sections: SheetSection[]): string {
  const out = [`# ${title}: cheat sheet`, '', 'From AIMLify. Formulas use LaTeX notation.', ''];
  for (const s of sections) {
    out.push(`## ${s.title}`, '', s.summary, '');
    for (const f of s.formulas) out.push('$$', f, '$$', '');
    for (const k of s.keyPoints) out.push(`> ${k.title ? `**${k.title}.** ` : ''}${k.text.replace(/\n/g, '\n> ')}`, '');
  }
  return out.join('\n');
}

export function CheatSheet() {
  const { moduleId } = useParams();
  const mod = moduleId ? moduleById[moduleId] : undefined;
  const pushToast = useUI((s) => s.pushToast);
  const { bodies, error } = useLessonBodies(mod ? mod.lessons.map((l) => l.id) : []);
  if (!mod) return <NotFound />;
  const track = trackById[mod.trackId];
  const sections = bodies ? mod.lessons.map((l, i) => sheetFor(l, bodies[i])) : [];

  const share = async () => {
    const ok = await saveTextFile(`${mod.id}-cheat-sheet.md`, sheetToMarkdown(mod.title, sections), `${mod.title} cheat sheet`, 'text/markdown');
    if (!ok) pushToast({ kind: 'error', title: 'Could not share', body: 'The cheat sheet could not be handed to another app.' });
  };

  return (
    <div className="mx-auto max-w-4xl">
      <div className="no-print mb-5 flex flex-wrap items-center gap-2">
        <Link to={`/learn/${track.id}`} className="inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
          <ArrowLeft className="h-4 w-4" /> {track.title}
        </Link>
        <div className="ml-auto flex flex-wrap justify-end gap-2">
          {!isMobileApp && (
            <Button variant="secondary" onClick={() => window.print()}>
              <Printer className="h-4 w-4" /> Print or save as PDF
            </Button>
          )}
          <Button variant="secondary" onClick={() => void share()} disabled={!bodies}>
            <FileDown className="h-4 w-4" /> {isMobileApp ? 'Share as Markdown' : 'Save as Markdown'}
          </Button>
        </div>
      </div>

      <div className="mb-6 border-b-4 pb-4" style={{ borderColor: track.theme.hex }}>
        <div className={cn('text-xs font-bold tracking-widest uppercase', track.theme.text)}>{track.title} · cheat sheet</div>
        <h1 className="font-display text-3xl font-bold text-ink sm:text-4xl">{mod.title}</h1>
        <p className="mt-1 text-muted">{mod.description}</p>
      </div>

      {!bodies &&
        (error ? (
          <DidNotLoad what="page" />
        ) : (
          <div className="grid h-[40vh] place-items-center text-center text-muted">
            <LoaderCircle className="h-7 w-7 animate-spin" />
          </div>
        ))}

      {/* Two balanced columns (lessons read down the first, then the second), so short cards never stretch. */}
      <div className="gap-4 md:columns-2">
        {sections.map((s) => (
          <section key={s.lessonId} className="print-avoid-break mb-4 break-inside-avoid rounded-2xl border border-line bg-surface p-4">
            <Link to={`/lesson/${s.lessonId}`} className="font-display text-lg font-bold text-ink hover:underline">
              {s.title}
            </Link>
            <p className="mt-1 text-sm text-muted">{s.summary}</p>
            {s.formulas.length > 0 && (
              <div className="mt-2 space-y-1 overflow-x-auto">
                {s.formulas.map((f) => (
                  <Markdown key={f} small>{`$$${f}$$`}</Markdown>
                ))}
              </div>
            )}
            {s.keyPoints.map((k, i) => (
              <div key={i} className="mt-2 rounded-xl bg-surface-2 px-3 py-2 text-sm">
                {k.title && <div className="font-semibold text-ink">{k.title}</div>}
                <Markdown small>{k.text}</Markdown>
              </div>
            ))}
            {s.formulas.length === 0 && s.keyPoints.length === 0 && <p className="mt-2 text-xs text-faint">No formulas in this lesson: open it for the full story.</p>}
          </section>
        ))}
      </div>
    </div>
  );
}
