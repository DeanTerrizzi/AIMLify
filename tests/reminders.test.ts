import { beforeEach, describe, expect, it, vi } from 'vitest';

/** Stands in for the phone: remembers what was asked of it. */
const phone = vi.hoisted(() => ({
  permission: 'granted' as 'granted' | 'denied' | 'prompt',
  /** What the learner would answer when asked. */
  answer: 'granted' as 'granted' | 'denied',
  asked: 0,
  schedules: 0,
  channels: [] as string[],
  pending: new Map<number, { id: number; title: string; body: string; schedule: { at: Date; allowWhileIdle: boolean }; isExactNotification: boolean; channelId: string; extra: { route: string } }>(),
  delivered: 0,
  tap: undefined as undefined | ((e: { actionId: string; notification: { extra?: unknown } }) => void),
  app: new Map<string, () => void>(),
}));

vi.mock('@/lib/native', async (original) => ({ ...(await original<typeof import('../src/lib/native')>()), isNativeApp: true, nativePlatform: 'android' }));
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (name: string, cb: () => void) => {
      phone.app.set(name, cb);
      return { remove: async () => void phone.app.delete(name) };
    },
  },
}));
vi.mock('@capacitor/local-notifications', () => ({
  LocalNotifications: {
    checkPermissions: async () => ({ display: phone.permission }),
    requestPermissions: async () => {
      phone.asked++;
      phone.permission = phone.answer;
      return { display: phone.permission };
    },
    createChannel: async ({ id }: { id: string }) => void phone.channels.push(id),
    cancel: async ({ notifications }: { notifications: { id: number }[] }) => notifications.forEach((n) => phone.pending.delete(n.id)),
    schedule: async ({ notifications }: { notifications: Parameters<typeof phone.pending.set>[1][] }) => {
      if (phone.permission !== 'granted') throw new Error('would have asked for permission');
      phone.schedules++;
      for (const n of notifications) phone.pending.set(n.id, n);
      return { notifications };
    },
    removeAllDeliveredNotifications: async () => void (phone.delivered = 0),
    addListener: async (_: string, cb: typeof phone.tap) => {
      phone.tap = cb;
      return { remove: async () => void (phone.tap = undefined) };
    },
  },
}));

import { allCards, lessons } from '../src/content';
import { configureFx } from '../src/lib/fx';
import { planReminders, startReminders, syncReminders, turnOnReminders } from '../src/lib/reminders';
import { addDays, dayKey } from '../src/lib/util';
import { initialData } from '../src/store/initial';
import { upNext, useProgress, type ProgressData } from '../src/store/progress';

const now = new Date(2026, 11, 24, 12, 0);
const today = dayKey(now);
const learner = (patch: Partial<ProgressData> = {}, settings: Partial<ProgressData['settings']> = {}): ProgressData => {
  const d = initialData();
  return { ...d, profile: { ...d.profile, onboarded: true }, settings: { ...d.settings, reminders: true, ...settings }, ...patch };
};
const card = (due: string) => ({ box: 2, due, reviews: 2, lapses: 0 });
const when = (d: Date) => `${dayKey(d)} ${d.getHours()}:${String(d.getMinutes()).padStart(2, '0')}`;

describe('planning reminders', () => {
  it('plans nothing unless reminders are on', () => {
    expect(planReminders(learner({}, { reminders: false }), now)).toEqual([]);
    expect(planReminders({ ...learner(), profile: { ...learner().profile, onboarded: false } }, now)).toEqual([]);
  });

  it('gets rarer and stops after two weeks', () => {
    const plan = planReminders(learner(), now);
    expect(plan.map((r) => when(r.at))).toEqual([0, 1, 2, 4, 7, 13].map((d) => `${addDays(today, d)} 19:00`));
    expect(plan.filter((r) => r.body.includes('last reminder')).map((r) => r.id)).toEqual([6]);
    expect(new Set(plan.map((r) => r.id)).size).toBe(plan.length);
  });

  it('leaves today out once something was learnt, or when the time has passed', () => {
    const first = (s: ProgressData, at = now) => dayKey(planReminders(s, at)[0].at);
    expect(first(learner({ dailyXp: { [today]: 5 } }))).toBe(addDays(today, 1));
    expect(first(learner({}, { reminderTime: '07:30' }))).toBe(addDays(today, 1));
    expect(first(learner(), new Date(2026, 11, 24, 19, 0))).toBe(addDays(today, 1));
    expect(first(learner(), new Date(2026, 11, 24, 18, 59))).toBe(today);
  });

  it('mentions the streak only while it can still be saved', () => {
    // Studied yesterday: today's reminder is about the streak, later ones aren't.
    const yesterday = learner({ streak: { current: 8, best: 9, lastDate: addDays(today, -1) } });
    expect(planReminders(yesterday, now).map((r) => r.title.includes('8-day streak'))).toEqual([true, false, false, false, false, false]);
    // Studied today: tomorrow's is.
    const done = learner({ streak: { current: 8, best: 9, lastDate: today }, dailyXp: { [today]: 10 } });
    expect(planReminders(done, now).map((r) => r.title.includes('8-day streak'))).toEqual([true, false, false, false, false]);
    // One day isn't a streak yet, and a streak that lapsed is over.
    expect(planReminders(learner({ streak: { current: 1, best: 1, lastDate: addDays(today, -1) } }), now)[0].title).not.toContain('streak');
    expect(planReminders(learner({ streak: { current: 8, best: 8, lastDate: addDays(today, -2) } }), now)[0].title).not.toContain('streak');
  });

  it('counts the flashcards due on the day it shows', () => {
    const [a, b, c] = allCards.map((x) => x.id);
    const plan = planReminders(learner({ cards: { [a]: card(today), [b]: card(addDays(today, 1)), [c]: card(addDays(today, 5)), removed: card(today) } }), now);
    expect(plan.map((r) => r.title)).toEqual(['1 flashcard to review', ...Array(3).fill('2 flashcards to review'), ...Array(2).fill('3 flashcards to review')]);
    expect(plan[0].body).toMatch(/^A few minutes keeps it fresh\. Next lesson: “/);
    expect(plan.every((r) => r.route === '/flashcards/review')).toBe(true);
  });

  it('opens the next lesson when no cards are due', () => {
    const [r] = planReminders(learner({ lastLessonId: lessons[2].id }), now);
    expect([r.title, r.route]).toEqual(['Time for a short session?', `/lesson/${lessons[2].id}`]);
    expect(r.body).toContain(lessons[2].title);
    const all = learner({ lessons: Object.fromEntries(lessons.map((l) => [l.id, { completedAt: 'x', score: 0, total: 0 }])) });
    expect(planReminders(all, now)[0].route).toBe('/practice');
  });

  it('keeps every text short enough for a notification', () => {
    const worst = [...lessons].sort((x, y) => y.title.length - x.title.length)[0];
    const cards = Object.fromEntries(allCards.map((x) => [x.id, card(today)]));
    for (const s of [learner({ lastLessonId: worst.id, cards }), learner({ lastLessonId: worst.id })])
      for (const r of planReminders(s, now)) {
        expect(r.title.length).toBeLessThanOrEqual(40);
        expect(r.body.length).toBeLessThanOrEqual(230);
      }
  });
});

describe('the next lesson', () => {
  const done = (...i: number[]) => Object.fromEntries(i.map((x) => [lessons[x].id, { completedAt: 'x', score: 0, total: 0 }]));
  it('is the one opened last, or the first unfinished one after it', () => {
    expect(upNext({ lessons: {}, lastLessonId: null })).toBe(lessons[0]);
    expect(upNext({ lessons: done(0), lastLessonId: null })).toBe(lessons[1]);
    expect(upNext({ lessons: {}, lastLessonId: lessons[5].id })).toBe(lessons[5]);
    // Lessons 6 and 7 were finished on another device.
    expect(upNext({ lessons: done(5, 6, 7), lastLessonId: lessons[5].id })).toBe(lessons[8]);
    expect(upNext({ lessons: done(lessons.length - 1), lastLessonId: lessons[lessons.length - 1].id })).toBe(lessons[0]);
    expect(upNext({ lessons: done(...lessons.keys()), lastLessonId: null })).toBeUndefined();
  });
});

describe('on the phone', () => {
  const settle = () => new Promise((r) => setTimeout(r, 20));
  beforeEach(async () => {
    configureFx({ sound: false, motion: false, confetti: false });
    useProgress.setState({ ...initialData(), ...learner({}, { reminders: false }) });
    await syncReminders();
    Object.assign(phone, { permission: 'prompt', answer: 'granted', asked: 0, schedules: 0, channels: [], delivered: 0 });
    phone.pending.clear();
  });

  it('asks for permission only when reminders are turned on', async () => {
    const stop = startReminders(() => undefined);
    await settle();
    expect([phone.asked, phone.pending.size]).toEqual([0, 0]);
    expect(await turnOnReminders()).toBe(true);
    expect(phone.asked).toBe(1);
    expect(useProgress.getState().settings).toMatchObject({ reminders: true, reminderAsked: true });
    expect(phone.pending.size).toBeGreaterThanOrEqual(5);
    expect(phone.channels).toEqual(['study-reminders']);
    for (const n of phone.pending.values()) {
      expect(n.schedule.at.getTime()).toBeGreaterThan(Date.now());
      // Exact alarms would open one of Android's settings screens.
      expect([n.isExactNotification, n.schedule.allowWhileIdle, n.channelId]).toEqual([false, true, 'study-reminders']);
    }
    stop();
  });

  it('stays off when permission is refused', async () => {
    phone.answer = 'denied';
    expect(await turnOnReminders()).toBe(false);
    expect(useProgress.getState().settings).toMatchObject({ reminders: false, reminderAsked: true });
    expect(phone.pending.size).toBe(0);
  });

  it('never asks again by itself after permission was taken away', async () => {
    await turnOnReminders();
    phone.permission = 'denied';
    useProgress.getState().setSettings({ reminderTime: '08:15' });
    await syncReminders();
    expect([phone.asked, phone.pending.size]).toEqual([1, 0]);
  });

  it('sends a new plan only when something changed, and drops today’s after studying', async () => {
    const late = new Date();
    late.setHours(23, 59);
    await turnOnReminders();
    useProgress.getState().setSettings({ reminderTime: '23:59' });
    await syncReminders();
    const before = phone.schedules;
    await syncReminders();
    await syncReminders();
    expect(phone.schedules).toBe(before);
    if (new Date() < late) expect(phone.pending.has(1)).toBe(true);
    useProgress.getState().awardXp(5, 'x');
    await syncReminders();
    expect([phone.schedules, phone.pending.has(1), phone.pending.size]).toEqual([before + 1, false, 5]);
    useProgress.getState().setSettings({ reminders: false });
    await syncReminders();
    expect(phone.pending.size).toBe(0);
  });

  it('updates when the app is left, and opens the right page on a tap', async () => {
    await turnOnReminders();
    const opened: string[] = [];
    const stop = startReminders((route) => opened.push(route));
    await settle();
    useProgress.getState().setSettings({ reminders: false });
    phone.app.get('pause')!();
    await settle();
    expect(phone.pending.size).toBe(0);
    phone.tap!({ actionId: 'tap', notification: { extra: { route: '/flashcards/review' } } });
    phone.tap!({ actionId: 'tap', notification: { extra: { route: `/lesson/${lessons[0].id}` } } });
    // Swiped away, a lesson that no longer exists, and nonsense.
    phone.tap!({ actionId: 'dismiss', notification: { extra: { route: '/practice' } } });
    phone.tap!({ actionId: 'tap', notification: { extra: { route: '/lesson/gone' } } });
    phone.tap!({ actionId: 'tap', notification: {} });
    expect(opened).toEqual(['/flashcards/review', `/lesson/${lessons[0].id}`]);
    stop();
    expect([phone.app.size, phone.tap]).toEqual([0, undefined]);
  });
});
