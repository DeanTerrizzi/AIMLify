import { Download, RefreshCw, Sparkles, X } from 'lucide-react';
import { installUpdate, openExternal } from '@/lib/platform';
import { isWebVersion } from '@/lib/web';
import { useUI } from '@/store/ui';
import { Button } from './ui';

export function UpdateBanner() {
  const update = useUI((s) => s.update);
  const dismissed = useUI((s) => s.updateDismissed);
  const dismiss = useUI((s) => s.dismissUpdate);
  if (!update || dismissed) return null;
  if (update.state !== 'available' && update.state !== 'downloaded' && update.state !== 'downloading') return null;

  return (
    <div className="relative z-10 mx-4 mt-3 flex items-center gap-3 rounded-2xl border border-brand/40 bg-gradient-to-r from-brand/15 to-brand-2/15 px-4 py-2.5 text-sm sm:mx-8 sm:mt-4">
      <Sparkles className="h-5 w-5 shrink-0 text-brand-ink" />
      <div className="min-w-0 flex-1 text-ink">
        {update.state === 'downloaded' ? (
          <>
            <b>AIMLify {update.version}</b> is ready — {isWebVersion ? 'reload' : 'restart'} to get the new lessons and features.
          </>
        ) : update.state === 'downloading' ? (
          <>Downloading update… {update.percent}%</>
        ) : (
          <>
            <b>AIMLify {update.version}</b> is available with new content and improvements.
          </>
        )}
      </div>
      {update.state === 'downloaded' && (
        <Button size="sm" variant="primary" onClick={installUpdate}>
          <RefreshCw className="h-4 w-4" /> {isWebVersion ? 'Reload' : 'Restart'} now
        </Button>
      )}
      {update.state === 'available' && !update.canAutoInstall && (
        <Button size="sm" variant="primary" onClick={() => openExternal(update.url)}>
          <Download className="h-4 w-4" /> Download
        </Button>
      )}
      <button type="button" onClick={dismiss} className="rounded-lg p-1 text-muted hover:text-ink" aria-label="Dismiss">
        <X className="h-4 w-4" />
      </button>
    </div>
  );
}
