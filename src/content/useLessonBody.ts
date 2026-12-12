import { useEffect, useState } from 'react';
import { cachedLessonBody, loadLessonBodies, loadLessonBody } from './index';
import type { LessonBody } from './types';

const asError = (e: unknown) => (e instanceof Error ? e : new Error(String(e)));

/**
 * Parsed content for several lessons. Bodies load on demand (one small chunk per lesson), so `bodies` is
 * missing until every one is in the cache. Bodies already cached are returned straight away, so a
 * prefetched lesson never flashes a placeholder.
 */
export function useLessonBodies(ids: readonly string[]): { bodies?: LessonBody[]; error?: Error } {
  const key = ids.join('\n');
  const [, setLoaded] = useState(0);
  const [failure, setFailure] = useState<{ key: string; error: Error }>();
  const cached = ids.map(cachedLessonBody);
  const bodies = cached.every((b) => b !== undefined) ? (cached as LessonBody[]) : undefined;

  useEffect(() => {
    const list = key ? key.split('\n') : [];
    if (list.every((id) => cachedLessonBody(id))) return;
    let live = true;
    loadLessonBodies(list).then(
      () => live && setLoaded((n) => n + 1),
      (e: unknown) => live && setFailure({ key, error: asError(e) }),
    );
    return () => {
      live = false;
    };
  }, [key]);

  return { bodies, error: failure?.key === key ? failure.error : undefined };
}

/** One lesson's parsed content (see useLessonBodies). */
export function useLessonBody(id: string | undefined): { body?: LessonBody; error?: Error } {
  const { bodies, error } = useLessonBodies(id ? [id] : []);
  return { body: bodies?.[0], error };
}

/** Starts loading a lesson in the background (for the lesson the learner is likely to open next). */
export function prefetchLessonBody(id: string): void {
  if (!cachedLessonBody(id)) loadLessonBody(id).catch(() => undefined);
}
