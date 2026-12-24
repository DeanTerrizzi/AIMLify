import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Download, NotebookPen, StickyNote } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Button, PageHeader } from '@/components/ui';
import { lessonById, moduleById, trackById } from '@/content';
import { saveTextFile } from '@/lib/files';
import { useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';

/** All of the learner's notes as one Markdown document, in curriculum order. */
export function notesToMarkdown(notes: Record<string, { text: string; updatedAt: string }>): string {
  const ids = Object.keys(notes)
    .filter((id) => lessonById[id] && notes[id].text.trim())
    .sort((a, b) => lessonById[a].globalIndex - lessonById[b].globalIndex);
  const out: string[] = ['# My AIMLify notes', '', `Exported ${new Date().toISOString().slice(0, 10)}.`, ''];
  let module = '';
  for (const id of ids) {
    const l = lessonById[id];
    if (l.moduleId !== module) {
      module = l.moduleId;
      out.push(`## ${trackById[l.trackId].title}: ${moduleById[l.moduleId].title}`, '');
    }
    out.push(`### ${l.title}`, '', notes[id].text.trim(), '');
  }
  return out.join('\n');
}

export function Notes() {
  const notes = useProgress((s) => s.notes);
  const pushToast = useUI((s) => s.pushToast);
  const ids = useMemo(
    () =>
      Object.keys(notes)
        .filter((id) => lessonById[id] && notes[id].text.trim())
        .sort((a, b) => lessonById[a].globalIndex - lessonById[b].globalIndex),
    [notes],
  );

  const doExport = async () => {
    const ok = await saveTextFile(`aimlify-notes-${new Date().toISOString().slice(0, 10)}.md`, notesToMarkdown(notes), 'My AIMLify notes', 'text/markdown');
    pushToast(ok ? { kind: 'info', title: 'Notes exported', body: 'A Markdown file with every note, in curriculum order.' } : { kind: 'error', title: 'Export failed', body: 'The notes could not be shared.' });
  };

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        eyebrow="Library"
        title="My notes"
        subtitle="Everything you've written on lessons, in curriculum order. Notes live on this device and are included in progress backups."
        icon={<StickyNote className="h-7 w-7" />}
        right={
          ids.length > 0 ? (
            <Button variant="secondary" onClick={() => void doExport()}>
              <Download className="h-4 w-4" /> Export as Markdown
            </Button>
          ) : undefined
        }
      />
      {ids.length === 0 ? (
        <div className="flex flex-col items-center gap-4 py-12 text-center">
          <Mascot size={96} mood="think" />
          <SpeechBubble tail="top" className="max-w-md">No notes yet. Open any lesson and tap “Add a note” at the bottom: a few lines in your own words make ideas stick.</SpeechBubble>
          <Link to="/learn">
            <Button variant="primary">
              Go to lessons <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      ) : (
        <div className="grid gap-4">
          {ids.map((id) => {
            const l = lessonById[id];
            const track = trackById[l.trackId];
            return (
              <article key={id} className="rounded-2xl border border-line bg-surface p-4">
                <div className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1">
                  <span className={`text-xs font-bold tracking-wide uppercase ${track.theme.text}`}>{moduleById[l.moduleId].title}</span>
                  {notes[id].updatedAt && <span className="text-xs text-faint">· edited {new Date(notes[id].updatedAt).toLocaleDateString()}</span>}
                  <Link to={`/lesson/${id}`} className="ml-auto inline-flex items-center gap-1 text-sm font-semibold text-brand-ink hover:underline">
                    <NotebookPen className="h-3.5 w-3.5" /> Open lesson
                  </Link>
                </div>
                <h2 className="font-display text-lg font-bold text-ink">{l.title}</h2>
                <div className="mt-1">
                  <Markdown small>{notes[id].text}</Markdown>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
