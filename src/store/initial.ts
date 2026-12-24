import type { ProgressData } from './progress';

export function initialData(): ProgressData {
  return {
    schema: 1,
    profile: { name: '', avatar: '🤖', experience: 'new', role: 'curious', dailyGoal: 50, onboarded: false, createdAt: new Date().toISOString() },
    xp: 0,
    dailyXp: {},
    ledger: {},
    device: '',
    lessons: {},
    quiz: {},
    problems: {},
    exercises: {},
    cards: {},
    cardReviews: 0,
    labs: {},
    achievements: {},
    napkin: { best: {}, history: [] },
    doctor: { games: 0, best: 0, perfect: 0 },
    mock: { sessions: 0, best: 0, history: [] },
    projects: {},
    exams: {},
    drills: { gauntlet: { games: 0, best: 0, bestStreak: 0 }, shapes: { games: 0, best: 0 } },
    notes: {},
    placement: null,
    rounds: { history: [], seen: [] },
    loops: { history: [] },
    streak: { current: 0, best: 0, lastDate: null },
    lastLessonId: null,
    lastSeenVersion: null,
    settings: { theme: 'dark', sound: true, reduceMotion: false, confetti: true, reminders: false, reminderTime: '19:00', reminderAsked: false },
  };
}

/* ------------------------- XP by device and day ------------------------- */

/**
 * XP earned before 0.6.0 sits under this shared key: nobody knows which device earned it. Two devices
 * that share a history (one started from the other's backup) then count it once, not twice.
 */
export const EARLIER = 'earlier';
/** XP that belongs to no particular day. */
export const UNDATED = '';

export type Ledger = Record<string, Record<string, number>>;

/** A random name for this installation in the ledger. It identifies nothing else and is never sent anywhere. */
export function newDeviceId(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => b.toString(16).padStart(2, '0')).join('');
}

/** Total XP and XP per day, over all devices. */
export function ledgerTotals(ledger: Ledger): { xp: number; dailyXp: Record<string, number> } {
  let xp = 0;
  const dailyXp: Record<string, number> = {};
  for (const days of Object.values(ledger)) {
    for (const [day, amount] of Object.entries(days)) {
      xp += amount;
      if (day !== UNDATED) dailyXp[day] = (dailyXp[day] ?? 0) + amount;
    }
  }
  return { xp, dailyXp };
}

/**
 * Makes the ledger account for all of the XP. Saves from before 0.6.0 have no ledger, and an older version of
 * the app adds XP without writing it there; whatever is missing goes to this device, or to the shared key if
 * there is no ledger yet.
 */
export function withLedger<T extends Pick<ProgressData, 'xp' | 'dailyXp' | 'ledger' | 'device'>>(data: T): T {
  const known = ledgerTotals(data.ledger);
  const missing: Record<string, number> = {};
  let total = known.xp;
  for (const [day, amount] of Object.entries(data.dailyXp)) {
    const gap = amount - (known.dailyXp[day] ?? 0);
    if (gap > 0) {
      missing[day] = gap;
      total += gap;
    }
  }
  if (data.xp > total) missing[UNDATED] = data.xp - total;
  if (!Object.keys(missing).length) return data;
  const key = Object.keys(data.ledger).length && data.device ? data.device : EARLIER;
  const days = { ...data.ledger[key] };
  for (const [day, amount] of Object.entries(missing)) days[day] = (days[day] ?? 0) + amount;
  return { ...data, ledger: { ...data.ledger, [key]: days } };
}
