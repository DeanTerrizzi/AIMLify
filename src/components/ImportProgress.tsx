import { useRef, useState, type ReactNode } from 'react';
import type { Backup } from '@/lib/backupFormat';
import { nativePlatform } from '@/lib/native';
import { useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';
import { Button, Modal } from './ui';

/** Imports pull in every project's files, so they load when they're needed. */
const load = () => import('@/lib/backup');
type Tally = ReturnType<Awaited<ReturnType<typeof load>>['tally']>;

interface Found {
  backup: Backup;
  here: Tally;
  file: Tally;
  both: Tally;
  nothingNew: boolean;
}

const ROWS: { key: keyof Tally; label: string }[] = [
  { key: 'xp', label: 'XP' },
  { key: 'lessons', label: 'Lessons' },
  { key: 'problems', label: 'Problems solved' },
  { key: 'exercises', label: 'Exercises' },
  { key: 'projectSteps', label: 'Project steps' },
  { key: 'cards', label: 'Flashcards' },
  { key: 'bestStreak', label: 'Best streak (days)' },
];
const n = (x: number) => x.toLocaleString('en-US');
export const dateTime = (iso: string) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' });

function Row({ label, cells }: { label: string; cells: string[] }) {
  return (
    <tr className="border-t border-line first:border-t-0">
      <th scope="row" className="py-1.5 pr-3 text-left font-medium text-ink-soft">
        {label}
      </th>
      {cells.map((c, i) => (
        <td key={i} className={`py-1.5 pl-3 text-right tabular ${i === cells.length - 1 ? 'font-bold text-ink' : 'text-muted'}`}>
          {c}
        </td>
      ))}
    </tr>
  );
}

/**
 * Choosing a backup file, seeing what's in it, and combining it with the progress here. Returns `choose` (opens
 * the file picker) and `dialog`, which the page has to render.
 */
export function useProgressImport(onImported?: () => void): { choose: () => void; dialog: ReactNode } {
  const onboarded = useProgress((s) => s.profile.onboarded);
  const fileRef = useRef<HTMLInputElement>(null);
  const [found, setFound] = useState<Found | null>(null);
  const [replacing, setReplacing] = useState(false);
  const pushToast = useUI((s) => s.pushToast);
  const close = () => {
    setFound(null);
    setReplacing(false);
  };

  const read = async (file: File) => {
    try {
      const b = await load();
      const backup = b.readBackup(await file.text());
      if (!backup) {
        pushToast({ kind: 'error', title: 'That file isn’t an AIMLify backup', body: 'Choose the .json file that “Export progress” made.' });
        return;
      }
      setFound({ backup, here: b.tallyHere(), file: b.tally(backup), both: b.tally(b.combined(backup)), nothingNew: b.nothingNew(backup) });
    } catch {
      pushToast({ kind: 'error', title: 'The file couldn’t be read', body: 'Nothing was changed. Try exporting it again.' });
    }
  };

  const finish = async (mode: 'combine' | 'replace') => {
    if (!found) return;
    const { importBackup, tallyHere } = await load();
    const fresh = !onboarded;
    const unlocked = importBackup(found.backup, mode);
    const total = tallyHere();
    const name = found.backup.progress.profile.name;
    const achievements = unlocked ? `, and unlocked ${unlocked} ${unlocked === 1 ? 'achievement' : 'achievements'}` : '';
    pushToast({
      kind: 'info',
      title: fresh ? `Welcome back${name ? `, ${name}` : ''}!` : mode === 'combine' ? 'Progress combined' : 'Progress replaced',
      body: `You have ${n(total.lessons)} ${total.lessons === 1 ? 'lesson' : 'lessons'} and ${n(total.xp)} XP here now${achievements}.${fresh ? '' : ' You can undo this in Settings.'}`,
    });
    close();
    onImported?.();
  };

  const profile = found?.backup.progress.profile;
  const dialog = (
    <>
      <input
        ref={fileRef}
        type="file"
        // Android greys out .json files whose type it doesn't know, so there every file can be chosen.
        accept={nativePlatform === 'android' ? undefined : 'application/json,.json'}
        className="hidden"
        aria-label="Backup file"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void read(f);
          e.target.value = '';
        }}
      />
      <Modal open={found !== null} onClose={close} labelledBy="import-title">
        {found && profile && (
          <>
            <div id="import-title" className="pr-8 font-display text-xl font-bold text-ink">
              {replacing ? 'Replace your progress here?' : 'Import progress'}
            </div>
            {replacing ? (
              <p className="mt-2 text-sm text-muted">
                The {n(found.here.lessons)} {found.here.lessons === 1 ? 'lesson' : 'lessons'} and {n(found.here.xp)} XP you have here go, and the file’s {n(found.file.lessons)}{' '}
                {found.file.lessons === 1 ? 'lesson' : 'lessons'} and {n(found.file.xp)} XP take their place, with the file’s name and settings. You can undo this in Settings for 30 days.
              </p>
            ) : (
              <>
                <p className="mt-1 text-sm text-muted">
                  {profile.avatar} {profile.name || 'Progress'}
                  {found.backup.exportedAt && ` · saved ${dateTime(found.backup.exportedAt)}`}
                </p>
                <table className="mt-4 w-full text-sm">
                  {onboarded && (
                    <thead>
                      <tr className="text-xs text-faint">
                        <td />
                        {['Here', 'File', 'Combined'].map((h) => (
                          <th key={h} scope="col" className="pb-1.5 pl-3 text-right font-semibold">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                  )}
                  <tbody>
                    {ROWS.map(({ key, label }) => (
                      <Row key={key} label={label} cells={(onboarded ? [found.here, found.file, found.both] : [found.file]).map((t) => n(t[key]))} />
                    ))}
                  </tbody>
                </table>
                {onboarded && (
                  <p className="mt-4 text-sm text-muted">
                    {found.nothingNew
                      ? 'Everything in this file is already here.'
                      : 'Combining keeps what you did in both places and counts it once. Your name and settings stay as they are here. If a project file differs, the version that passes more steps is kept, or else the newer one.'}
                  </p>
                )}
              </>
            )}
            {/* On a narrow phone the main button moves above the others. */}
            <div className="mt-6 flex flex-wrap-reverse justify-end gap-2">
              <Button variant="ghost" onClick={replacing ? () => setReplacing(false) : close}>
                {replacing ? 'Back' : found.nothingNew && onboarded ? 'Close' : 'Cancel'}
              </Button>
              {replacing ? (
                <Button variant="danger" onClick={() => void finish('replace')}>
                  Replace
                </Button>
              ) : onboarded ? (
                <>
                  <Button variant="secondary" onClick={() => setReplacing(true)}>
                    Use only the file…
                  </Button>
                  {!found.nothingNew && (
                    <Button variant="primary" onClick={() => void finish('combine')}>
                      Combine
                    </Button>
                  )}
                </>
              ) : (
                <Button variant="primary" onClick={() => void finish('replace')}>
                  Use this progress
                </Button>
              )}
            </div>
          </>
        )}
      </Modal>
    </>
  );

  return { choose: () => fileRef.current?.click(), dialog };
}
