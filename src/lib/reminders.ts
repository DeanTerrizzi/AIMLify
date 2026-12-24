/**
 * Study reminders in the phone apps: a notification on days without any study yet, with the streak that's at
 * stake and the flashcards that are due.
 *
 * The phone shows them by itself, so nothing is sent anywhere. Every visit plans the next two weeks again:
 * today's reminder disappears as soon as something is learnt, and someone who stays away hears from the app
 * less and less, then not at all.
 */
import { allCards, lessonById } from '@/content';
import { dueCards, upNext, useProgress, type ProgressData } from '@/store/progress';
import { isNativeApp, nativePlatform } from './native';
import { addDays, dayKey } from './util';

export interface Reminder {
  id: number;
  at: Date;
  title: string;
  body: string;
  /** The page a tap opens. */
  route: string;
}

/** Days after the last visit on which a reminder goes out. */
const AFTER_DAYS = [0, 1, 2, 4, 7, 13];
const IDS = AFTER_DAYS.map((_, i) => i + 1);
const CHANNEL = 'study-reminders';

const cards = (n: number) => `${n} ${n === 1 ? 'flashcard' : 'flashcards'}`;

/** The reminders to schedule now, for someone who doesn't open the app again. */
export function planReminders(s: ProgressData, now = new Date()): Reminder[] {
  if (!s.settings.reminders || !s.profile.onboarded) return [];
  const [hour, minute] = s.settings.reminderTime.split(':').map(Number);
  const today = dayKey(now);
  const ids = allCards.map((c) => c.id);
  const next = upNext(s);
  return AFTER_DAYS.flatMap((days, i) => {
    const at = new Date(now.getFullYear(), now.getMonth(), now.getDate() + days, hour, minute);
    if (at <= now || (days === 0 && s.dailyXp[today])) return [];
    const day = addDays(today, days);
    const due = dueCards(s.cards, ids, day).due.length;
    // The streak is alive on this day only if the day before had some study in it.
    const streak = s.streak.lastDate === addDays(day, -1) ? s.streak.current : 0;
    const lesson = next ? `Next lesson: “${next.title}”, about ${next.minutes} minutes.` : 'You’ve finished every lesson. Fancy a practice problem?';
    const title = streak > 1 ? `Keep your ${streak}-day streak going` : due ? `${cards(due)} to review` : 'Time for a short session?';
    const body = !due ? lesson : streak > 1 ? `${cards(due)} ${due === 1 ? 'is' : 'are'} due. A few minutes is enough.` : `A few minutes keeps ${due === 1 ? 'it' : 'them'} fresh. ${lesson}`;
    const end = i === AFTER_DAYS.length - 1 ? ' This is the last reminder until you open AIMLify again.' : '';
    return [{ id: IDS[i], at, title, body: body + end, route: due ? '/flashcards/review' : next ? `/lesson/${next.id}` : '/practice' }];
  });
}

/* ------------------------------ Talking to the phone ------------------------------ */

/** Returns the module, not the plugin: see `preferencesModule` in native.ts. */
const notifications = () => import('@capacitor/local-notifications');

/** What the phone has been given, so an unchanged plan isn't sent again. */
let given: string | null = null;
let queue: Promise<void> = Promise.resolve();

async function sync(): Promise<void> {
  const plan = planReminders(useProgress.getState());
  const key = JSON.stringify(plan);
  if (key === given) return;
  const { LocalNotifications } = await notifications();
  await LocalNotifications.cancel({ notifications: IDS.map((id) => ({ id })) });
  // Scheduling without permission would ask for it: that only happens when the learner turns reminders on.
  if (plan.length && (await LocalNotifications.checkPermissions()).display === 'granted') {
    if (nativePlatform === 'android') await LocalNotifications.createChannel({ id: CHANNEL, name: 'Study reminders', description: 'A nudge on days you haven’t studied yet', importance: 3 });
    await LocalNotifications.schedule({
      notifications: plan.map(({ id, at, title, body, route }) => ({
        id,
        title,
        body,
        largeBody: body,
        channelId: CHANNEL,
        extra: { route },
        schedule: { at, allowWhileIdle: true },
        // Up to an hour late is fine. Exact ones need a special permission, and asking for it opens a settings screen.
        isExactNotification: false,
      })),
    });
  }
  given = key;
}

/** Bring the phone's scheduled reminders up to date. Never rejects, and never runs twice at once. */
export function syncReminders(): Promise<void> {
  if (!isNativeApp) return Promise.resolve();
  queue = queue.then(sync).catch(() => {
    given = null;
  });
  return queue;
}

/** Asks for permission to show notifications, and turns reminders on if it's given. */
export async function turnOnReminders(): Promise<boolean> {
  let allowed = false;
  try {
    const { LocalNotifications } = await notifications();
    allowed = (await LocalNotifications.requestPermissions()).display === 'granted';
  } catch {
    /* no notifications on this device */
  }
  useProgress.getState().setSettings({ reminders: allowed, reminderAsked: true });
  given = null;
  await syncReminders();
  return allowed;
}

export async function remindersAllowed(): Promise<boolean> {
  try {
    const { LocalNotifications } = await notifications();
    return (await LocalNotifications.checkPermissions()).display === 'granted';
  } catch {
    return false;
  }
}

/** On start-up in the phone apps: plan the reminders, keep the plan current, and open the right page on a tap. */
export function startReminders(open: (route: string) => void): () => void {
  if (!isNativeApp) return () => undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const now = () => {
    clearTimeout(timer);
    void syncReminders();
  };
  const unsubscribe = useProgress.subscribe(() => {
    clearTimeout(timer);
    timer = setTimeout(now, 1500);
  });
  let stopped = false;
  const listeners: { remove(): Promise<void> }[] = [];
  const keep = (l: { remove(): Promise<void> }) => (stopped ? void l.remove() : void listeners.push(l));
  void (async () => {
    try {
      const [{ LocalNotifications }, { App }] = await Promise.all([notifications(), import('@capacitor/app')]);
      keep(
        await LocalNotifications.addListener('localNotificationActionPerformed', ({ actionId, notification }) => {
          const route = (notification?.extra as { route?: unknown } | undefined)?.route;
          if (actionId === 'tap' && typeof route === 'string' && pageExists(route)) open(route);
        }),
      );
      // Whoever opens the app has seen the reminders that are still showing.
      const clear = () => void LocalNotifications.removeAllDeliveredNotifications().catch(() => undefined);
      keep(await App.addListener('pause', now));
      keep(
        await App.addListener('resume', () => {
          clear();
          now();
        }),
      );
      clear();
    } catch {
      /* no notifications on this device */
    }
    now();
  })();
  return () => {
    stopped = true;
    clearTimeout(timer);
    unsubscribe();
    for (const l of listeners) void l.remove();
  };
}

/** A reminder may have been written by an older version of the app, for a lesson that has since been renamed. */
function pageExists(route: string): boolean {
  const lesson = /^\/lesson\/(.+)$/.exec(route)?.[1];
  return route.startsWith('/') && (!lesson || lesson in lessonById);
}
