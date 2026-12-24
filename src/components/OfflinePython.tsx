import { useEffect, useRef, useState } from 'react';
import { CircleCheck, Download, LoaderCircle, Trash2, X } from 'lucide-react';
import { clearPackages, downloadPackages, EXTRA_PACKAGES, savedPackages } from '@/lib/pythonPackages';
import { useUI } from '@/store/ui';
import { Button, Card, ProgressBar, SectionTitle } from './ui';

const TOTAL = EXTRA_PACKAGES.reduce((n, p) => n + p.bytes, 0);
const mb = (bytes: number) => Math.round(bytes / 1e6);

/** Settings card: which Python packages are on this device, with a button that fetches the rest. */
export function OfflinePython() {
  const pushToast = useUI((s) => s.pushToast);
  const [done, setDone] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);

  const refresh = async () => {
    const saved = await savedPackages();
    setDone(EXTRA_PACKAGES.filter((p) => saved.has(p.file)).reduce((n, p) => n + p.bytes, 0));
  };

  useEffect(() => {
    void refresh();
    return () => abort.current?.abort();
  }, []);

  const download = async () => {
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    try {
      await downloadPackages((bytes) => setDone(bytes), controller.signal);
      pushToast({ kind: 'info', title: 'Python is ready for offline use', body: 'No connection needed any more.' });
    } catch (err) {
      if (!controller.signal.aborted) {
        const reason = err instanceof TypeError ? 'Check your internet connection and try again.' : (err as Error).message;
        pushToast({ kind: 'error', title: 'The download stopped', body: `${reason} What’s already here is kept.` });
      }
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const complete = done !== null && done >= TOTAL;
  return (
    <Card className="p-6">
      <SectionTitle>Offline Python</SectionTitle>
      <p className="mb-4 text-sm text-muted">
        Python and NumPy are built into the app, so most exercises work without a connection. Some also need larger packages, such as pandas, scikit-learn and Matplotlib. Each one downloads the first time you use it and stays on this device.
      </p>
      {complete ? (
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-2 text-sm font-semibold text-good-ink">
            <CircleCheck className="h-4 w-4" /> Every package is on this device ({mb(TOTAL)} MB)
          </span>
          <Button variant="ghost" size="sm" onClick={() => void clearPackages().then(refresh)}>
            <Trash2 className="h-4 w-4" /> Remove them
          </Button>
        </div>
      ) : (
        <div className="space-y-3">
          {done !== null && (done > 0 || busy) && (
            <div>
              <ProgressBar value={done / TOTAL} shimmer={busy} />
              <div className="mt-1.5 text-xs text-muted" role="status">
                {mb(done)} of {mb(TOTAL)} MB on this device
              </div>
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            {busy ? (
              <Button variant="secondary" onClick={() => abort.current?.abort()}>
                <LoaderCircle className="h-4 w-4 animate-spin" /> Downloading… <X className="ml-1 h-4 w-4" /> Cancel
              </Button>
            ) : (
              <Button variant="secondary" onClick={() => void download()} disabled={done === null}>
                <Download className="h-4 w-4" /> Download {done ? 'the rest' : 'all packages'} ({mb(TOTAL - (done ?? 0))} MB)
              </Button>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}
