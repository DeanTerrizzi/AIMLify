import { AppWindow, ExternalLink } from 'lucide-react';
import { openExternal, REPO_URL } from '@/lib/platform';
import { isInstalled, useInstall } from '@/lib/web';
import { Button, Card, SectionTitle } from './ui';

const APPLE_MOBILE = /iPhone|iPad/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
const SAFARI = /Safari\//.test(navigator.userAgent) && !/Chrom(e|ium)\/|Edg\/|Firefox\//.test(navigator.userAgent);

/** Settings card for the browser version: what's different here, and how to install it or get the app. */
export function BrowserVersion() {
  const install = useInstall();
  const installed = isInstalled();
  return (
    <Card className="p-6">
      <SectionTitle>Browser version</SectionTitle>
      <p className="text-sm text-muted">
        This is the full AIMLify, running in your browser. Your progress is saved in this browser only, and browsers sometimes clear saved data
        {SAFARI && !installed ? ': Safari does after a week without a visit, unless AIMLify is on your Home Screen or in your Dock' : ''}. So export a backup now and then, or use the free app for Mac, Windows, Linux or Android.
      </p>
      {!installed && !install && SAFARI && (
        <p className="mt-3 text-sm text-ink-soft">
          {APPLE_MOBILE ? (
            <>
              To add it to your Home Screen, tap <b>Share</b>, then <b>Add to Home Screen</b>.
            </>
          ) : (
            <>
              To add it to your Dock, choose <b>File</b>, then <b>Add to Dock</b>.
            </>
          )}{' '}
          The copy it opens keeps its own progress, so export yours first and import it there.
        </p>
      )}
      <div className="mt-4 flex flex-wrap gap-2">
        {install && !installed && (
          <Button variant="secondary" onClick={install}>
            <AppWindow className="h-4 w-4" /> Install AIMLify
          </Button>
        )}
        <Button variant={install && !installed ? 'ghost' : 'secondary'} onClick={() => openExternal(`${REPO_URL}/releases/latest`)}>
          <ExternalLink className="h-4 w-4" /> Get the app
        </Button>
      </div>
    </Card>
  );
}
