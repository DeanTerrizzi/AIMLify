import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { CircleCheck, Download, LoaderCircle, Trash2, X } from 'lucide-react';
import { savedWhere } from '@/lib/platform';
import { clearPackages, downloadPackages, EXTRA_PACKAGES, savedPackages } from '@/lib/pythonPackages';
import { isWebVersion, offlineCopy, removeOfflineCopy, saveEverything } from '@/lib/web';
import { useUI } from '@/store/ui';
import { Button, Card, ProgressBar, SectionTitle } from './ui';

interface Amount {
  done: number;
  total: number;
}

const mb = (bytes: number) => Math.round(bytes / 1e6);

/** Something that can be downloaded in advance: how much of it is here, and a button that fetches the rest. */
function DownloadAhead({
  title,
  button,
  children,
  measure,
  start,
  remove,
}: {
  title?: string;
  button: string;
  children: ReactNode;
  /** What's here already, or null if this browser can't save files. */
  measure(): Promise<Amount | null>;
  start(onProgress: (done: number, total: number) => void, signal: AbortSignal): Promise<void>;
  remove(): Promise<unknown>;
}) {
  const pushToast = useUI((s) => s.pushToast);
  const [amount, setAmount] = useState<Amount | null>();
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => setAmount(await measure()), [measure]);
  useEffect(() => {
    void refresh();
    return () => abort.current?.abort();
  }, [refresh]);

  const download = async () => {
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    try {
      await start((done, total) => setAmount({ done, total }), controller.signal);
      pushToast({ kind: 'info', title: 'Ready for offline use', body: 'No connection needed any more.' });
    } catch (err) {
      if (!controller.signal.aborted) {
        const reason = err instanceof TypeError ? 'Check your internet connection and try again.' : (err as Error).message;
        pushToast({ kind: 'error', title: 'The download stopped', body: `${reason} What’s already here is kept.` });
      }
    } finally {
      await refresh();
      setBusy(false);
    }
  };

  const here = amount ? mb(amount.done) : 0;
  const total = amount ? mb(amount.total) : 0;
  return (
    <div>
      {title && <div className="mb-1 font-semibold text-ink">{title}</div>}
      <p className="mb-3 text-sm text-muted">{children}</p>
      {amount === null ? (
        <p className="text-sm text-faint">This browser isn’t letting AIMLify save files, perhaps because it’s a private window.</p>
      ) : amount && amount.done >= amount.total && !busy ? (
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-2 text-sm font-semibold text-good-ink">
            <CircleCheck className="h-4 w-4" /> All {savedWhere.replace('on this computer', 'on this device')} ({total} MB)
          </span>
          <Button variant="ghost" size="sm" onClick={() => void remove().then(refresh)}>
            <Trash2 className="h-4 w-4" /> Remove
          </Button>
        </div>
      ) : (
        <div className="space-y-3">
          {amount && (amount.done > 0 || busy) && (
            <div>
              <ProgressBar value={amount.done / amount.total} shimmer={busy} />
              <div className="mt-1.5 text-xs text-muted" role="status">
                {here} of {total} MB {savedWhere.replace('on this computer', 'on this device')}
              </div>
            </div>
          )}
          {busy ? (
            <Button variant="secondary" onClick={() => abort.current?.abort()}>
              <LoaderCircle className="h-4 w-4 animate-spin" /> Downloading… <X className="ml-1 h-4 w-4" /> Cancel
            </Button>
          ) : (
            <Button variant="secondary" onClick={() => void download()} disabled={!amount}>
              <Download className="h-4 w-4" /> {button} {amount && `(${total - here} MB)`}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}

const PACKAGES_TOTAL = EXTRA_PACKAGES.reduce((n, p) => n + p.bytes, 0);

async function measurePackages(): Promise<Amount> {
  const saved = await savedPackages();
  return { done: EXTRA_PACKAGES.filter((p) => saved.has(p.file)).reduce((n, p) => n + p.bytes, 0), total: PACKAGES_TOTAL };
}

/** Settings card: use AIMLify without a connection. The apps only lack some Python packages; a browser lacks more. */
export function OfflineUse() {
  const packages = (
    <DownloadAhead title={isWebVersion ? 'More Python packages' : undefined} button="Download all packages" measure={measurePackages} start={downloadPackages} remove={clearPackages}>
      {isWebVersion
        ? 'Some exercises also use pandas, scikit-learn, Matplotlib or other packages. Each one downloads the first time you need it and is then kept.'
        : 'Python and NumPy are built into the app, so most exercises work without a connection. Some also need larger packages, such as pandas, scikit-learn and Matplotlib. Each one downloads the first time you use it and stays on this device.'}
    </DownloadAhead>
  );
  return (
    <Card className="p-6">
      <SectionTitle>{isWebVersion ? 'Offline use' : 'Offline Python'}</SectionTitle>
      {isWebVersion ? (
        <div className="space-y-6">
          <DownloadAhead title="AIMLify" button="Save everything" measure={offlineCopy} start={saveEverything} remove={removeOfflineCopy}>
            Lessons and labs you’ve opened work without a connection. Save everything to have all the lessons, labs, projects and Python with NumPy ready offline.
          </DownloadAhead>
          {packages}
        </div>
      ) : (
        packages
      )}
    </Card>
  );
}
