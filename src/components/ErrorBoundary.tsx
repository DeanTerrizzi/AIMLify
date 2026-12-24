import { Component, useEffect, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { LoaderCircle, RotateCcw } from 'lucide-react';
import { isLoadFailure, isWebVersion, recover } from '@/lib/web';
import { Mascot } from './Mascot';
import { Button } from './ui';

/**
 * Catches an error in one part of the app, so the rest keeps working. The error is forgotten when `resetKey` changes
 * (for pages, when the learner goes to another one).
 */
export class ErrorBoundary extends Component<{ children: ReactNode; fallback(error: Error): ReactNode; resetKey?: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidUpdate(previous: { resetKey?: string }) {
    if (this.state.error && previous.resetKey !== this.props.resetKey) this.setState({ error: null });
  }
  render() {
    return this.state.error ? this.props.fallback(this.state.error) : this.props.children;
  }
}

/**
 * Shown where a page, lesson or lab should be when its files didn't load. In the browser version that's normal without
 * a connection, and after a new release (then the page moves to it by itself). The apps contain all of their files.
 */
export function DidNotLoad({ what }: { what: 'page' | 'lesson' | 'lab' }) {
  const [state, setState] = useState<'reloading' | 'offline' | 'failed'>(isWebVersion ? 'reloading' : 'failed');
  useEffect(() => {
    if (!isWebVersion) return;
    let live = true;
    void recover().then((s) => live && setState(s));
    // Coming back online is the learner's cue to try again, so do it for them.
    const retry = () => window.location.reload();
    window.addEventListener('online', retry);
    return () => {
      live = false;
      window.removeEventListener('online', retry);
    };
  }, []);

  if (state === 'reloading') {
    return (
      <div className="flex min-h-[40vh] items-center justify-center gap-3 text-muted" role="status">
        <LoaderCircle className="h-5 w-5 animate-spin" /> Loading the latest version…
      </div>
    );
  }
  return (
    <div className="flex min-h-[40vh] flex-col items-center justify-center gap-4 rounded-3xl border border-line bg-surface p-8 text-center" role="alert">
      <Mascot size={80} mood="think" />
      <div className="max-w-md text-muted">
        {state === 'offline'
          ? `You’re offline, and this ${what} isn’t saved in this browser yet. It opens as soon as you’re connected. To have everything with you next time, choose “Save everything” in Settings.`
          : `This ${what} didn’t load. Reloading usually fixes it.`}
      </div>
      <Button variant="primary" onClick={() => window.location.reload()}>
        <RotateCcw className="h-4 w-4" /> {state === 'offline' ? 'Try again' : 'Reload'}
      </Button>
    </div>
  );
}

/** Shown instead of a page that failed. */
export function PageProblem({ error }: { error: Error }) {
  if (isLoadFailure(error)) return <DidNotLoad what="page" />;
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center gap-4 text-center" role="alert">
      <Mascot size={110} mood="wow" />
      <h1 className="font-display text-2xl font-bold text-ink">This page ran into a problem</h1>
      <p className="max-w-md text-muted">Your progress is safe. Reload the app, or go back to the home page.</p>
      <pre className="max-w-full overflow-x-auto rounded-xl bg-surface-2 px-3 py-2 text-left text-xs text-faint">{error.message}</pre>
      <div className="flex gap-2">
        <Button variant="primary" onClick={() => window.location.reload()}>
          <RotateCcw className="h-4 w-4" /> Reload
        </Button>
        <Link to="/">
          <Button variant="secondary">Home</Button>
        </Link>
      </div>
    </div>
  );
}
