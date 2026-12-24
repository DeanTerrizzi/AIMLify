import { beforeEach, describe, expect, it, vi } from 'vitest';
import { exportBackup, importBackup, nothingNew, resetEverything, tallyHere, undoableImport, undoImport } from '../src/lib/backup';
import { readBackup, readProgress, writeBackup } from '../src/lib/backupFormat';
import { combineDrafts, combineProgress, combineWork, type FileFacts } from '../src/lib/combine';
import { configureFx } from '../src/lib/fx';
import { Random } from '../src/lib/random';
import { addDays } from '../src/lib/util';
import { projects } from '../src/content/projects';
import { editableStarters } from '../src/lib/projects';
import { EARLIER, initialData, ledgerTotals, UNDATED, withLedger } from '../src/store/initial';
import { useProgress, type ProgressData } from '../src/store/progress';
import { useWorkspace, type ProjectWork } from '../src/store/workspace';

/** Fields that belong to the device, not to what was learnt. */
const shared = ({ profile: _p, settings: _s, device: _d, lastLessonId: _l, lastSeenVersion: _v, ...rest }: ProgressData) => rest;

const iso = (day: number, minute = 0) => new Date(Date.UTC(2026, 10, 1 + day, 9, minute)).toISOString();
const key = (day: number) => addDays('2026-11-01', day);

/** Random progress on one device, with everything consistent the way the app keeps it. */
function randomProgress(rng: Random, device: string): ProgressData {
  const d = initialData();
  const some = (n: number, p = 0.5) => Array.from({ length: n }, (_, i) => i).filter(() => rng.next() < p);
  const int = (n: number) => Math.floor(rng.next() * n);
  d.device = device;
  d.ledger = { [device]: Object.fromEntries(some(12).map((i) => [key(i), 5 + int(100)])) };
  Object.assign(d, ledgerTotals(d.ledger));
  d.lessons = Object.fromEntries(
    some(8).map((i) => {
      const total = 1 + int(4); // the number of questions changes between versions
      return [`lesson-${i}`, { completedAt: iso(int(12), int(60)), score: int(total + 1), total }];
    }),
  );
  d.quiz = Object.fromEntries(some(8).map((i) => [`q${i}`, rng.next() < 0.5 ? { correct: true, firstTry: rng.next() < 0.5, attempts: 1 + int(3) } : { correct: false, firstTry: false, attempts: 1 + int(3), ...(rng.next() < 0.5 && { revealed: true }) }]));
  d.problems = Object.fromEntries(
    some(8).map((i) => {
      const status = (['solved', 'attempted', 'revealed'] as const)[int(3)];
      return [`p${i}`, { status, attempts: 1 + int(4), hints: int(3), ...(status === 'solved' && { solvedAt: iso(int(12), int(60)), xp: int(3) * 10 }) }];
    }),
  );
  d.exercises = Object.fromEntries(some(8).map((i) => [`x${i}`, iso(int(12), int(60))]));
  d.cards = Object.fromEntries(some(8).map((i) => [`c${i}`, { box: 1 + int(3), due: key(int(6)), reviews: 1 + int(3), lapses: int(2) }]));
  d.cardReviews = Object.values(d.cards).reduce((n, c) => n + c.reviews, 0);
  d.labs = Object.fromEntries(some(6).map((i) => [`lab${i}`, iso(int(12), int(60))]));
  d.achievements = Object.fromEntries(some(6).map((i) => [`a${i}`, iso(int(12), int(60))]));
  // Times are unique per device, as they are in real life (milliseconds).
  const at = (i: number) => `2026-11-${String(1 + i).padStart(2, '0')}T10:00:00.${device === 'phone' ? '1' : device === 'laptop' ? '2' : '3'}00Z`;
  d.mock.history = some(5).map((i) => ({ at: at(i), score: int(7), total: 6 }));
  d.mock.sessions = d.mock.history.length;
  d.mock.best = Math.max(0, ...d.mock.history.map((h) => h.score));
  d.rounds.history = some(5).map((i) => ({ at: at(i), format: 'phone', solved: int(3), total: 2, seconds: 900 }));
  d.rounds.seen = some(6).map((i) => `p${i}`).sort();
  d.exams = Object.fromEntries(
    some(3).map((t) => {
      const attempts = some(4).map((i) => ({ at: at(i), score: 50 + int(50), points: 20, total: 30, passed: rng.next() < 0.5, seconds: 100, byTopic: {} }));
      const passedAt = attempts.find((a) => a.passed)?.at;
      return [`track${t}`, { attempts, best: Math.max(0, ...attempts.map((a) => a.score)), ...(passedAt && { passedAt }), seen: [] }];
    }),
  );
  d.projects = Object.fromEntries(some(3).map((i) => [`proj${i}`, { steps: Object.fromEntries(some(4).map((s) => [`s${s}`, iso(int(12), int(60))])), hints: { s0: int(3) }, startedAt: iso(int(5)) }]));
  return d;
}

/** Same content, whatever order the keys are in. */
const sorted = (v: unknown): unknown =>
  Array.isArray(v) ? v.map(sorted) : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, x]) => [k, sorted(x)])) : v;
const plain = (d: ProgressData) => {
  const s = shared(d);
  return sorted({ ...s, rounds: { ...s.rounds, seen: [...s.rounds.seen].sort() } });
};

describe('combining progress', () => {
  it('keeps everything, in any order, and changes nothing the second time', () => {
    const rng = new Random(20261224);
    for (let trial = 0; trial < 300; trial++) {
      const [a, b, c] = ['phone', 'laptop', 'browser'].map((device) => randomProgress(rng, device));
      const ab = combineProgress(a, b);
      expect(plain(combineProgress(a, a))).toEqual(plain({ ...a, streak: combineProgress(a, a).streak }));
      expect(plain(combineProgress(b, a))).toEqual(plain(ab));
      expect(plain(combineProgress(ab, b))).toEqual(plain(ab));
      expect(plain(combineProgress(ab, a))).toEqual(plain(ab));
      expect(plain(combineProgress(ab, c))).toEqual(plain(combineProgress(a, combineProgress(b, c))));
      // Nothing gets lost, and separate work adds up.
      expect(ab.xp).toBe(a.xp + b.xp);
      for (const field of ['lessons', 'exercises', 'labs', 'achievements', 'problems', 'cards'] as const) {
        expect(Object.keys(ab[field]).sort()).toEqual([...new Set([...Object.keys(a[field]), ...Object.keys(b[field])])].sort());
      }
      for (const [id, p] of Object.entries(a.problems)) if (p.status === 'solved') expect(ab.problems[id].status).toBe('solved');
      expect(ab.streak.best).toBeGreaterThanOrEqual(Math.max(a.streak.best, b.streak.best));
    }
  });

  it('keeps this device’s name, settings and place', () => {
    const rng = new Random(5);
    const [a, b] = [randomProgress(rng, 'phone'), randomProgress(rng, 'laptop')];
    a.profile = { ...a.profile, name: 'Sam', onboarded: true, createdAt: iso(5) };
    b.profile = { ...b.profile, name: 'Somebody', role: 'infra', createdAt: iso(1) };
    b.settings = { ...b.settings, theme: 'light', reminders: true };
    a.lastLessonId = 'here';
    b.lastLessonId = 'there';
    const both = combineProgress(a, b);
    expect(both.profile).toEqual({ ...a.profile, createdAt: iso(1) });
    expect(both.settings).toEqual(a.settings);
    expect([both.device, both.lastLessonId]).toEqual(['phone', 'here']);
  });

  it('joins streaks across devices', () => {
    const on = (device: string, days: number[], current: number, best: number): ProgressData => {
      const d = { ...initialData(), device, ledger: { [device]: Object.fromEntries(days.map((x) => [key(x), 10])) } };
      return { ...d, ...ledgerTotals(d.ledger), streak: { current, best, lastDate: key(Math.max(...days)) } };
    };
    // Phone on days 1, 2 and 5; laptop on days 3 and 4: five days in a row together.
    const both = combineProgress(on('phone', [1, 2, 5], 1, 2), on('laptop', [3, 4], 2, 9));
    expect(both.streak).toEqual({ current: 5, best: 9, lastDate: key(5) });
    expect(both.dailyXp).toEqual(Object.fromEntries([1, 2, 3, 4, 5].map((x) => [key(x), 10])));
  });

  it('keeps both versions of a note, once', () => {
    const make = (text: string, updatedAt: string) => ({ ...initialData(), notes: { l: { text, updatedAt } } });
    const a = make('Softmax is a soft arg max.', iso(1));
    const b = make('Ask about temperature.', iso(2));
    const both = combineProgress(a, b);
    expect(both.notes.l).toEqual({ text: 'Ask about temperature.\n\n---\n\nSoftmax is a soft arg max.', updatedAt: iso(2) });
    expect(combineProgress(b, a).notes).toEqual(both.notes);
    expect(combineProgress(both, a).notes).toEqual(both.notes);
    // A longer version of the same note simply wins.
    expect(combineProgress(a, make('Softmax is a soft arg max. It never outputs 0.', iso(3))).notes.l.text).toBe('Softmax is a soft arg max. It never outputs 0.');
  });

  it('prefers the card that was reviewed more, then the one due sooner', () => {
    const make = (reviews: number, due: string, box: number) => ({ ...initialData(), cards: { c: { box, due, reviews, lapses: 0 } } });
    // Forgotten on the phone after sharing 12 reviews: the thirteenth review counts.
    expect(combineProgress(make(12, key(30), 5), make(13, key(1), 1)).cards.c).toEqual({ box: 1, due: key(1), reviews: 13, lapses: 0 });
    expect(combineProgress(make(13, key(30), 5), make(13, key(9), 4)).cards.c.due).toBe(key(9));
  });

  it('settles ties the same way on both devices', () => {
    const make = (score: number, total: number, lapses: number) => ({
      ...initialData(),
      lessons: { l: { completedAt: iso(1), score, total } },
      cards: { c: { box: 2, due: key(3), reviews: 2, lapses } },
    });
    // Half right in an older version with two questions, and in a newer one with four.
    const [a, b] = [make(1, 2, 1), make(2, 4, 0)];
    for (const both of [combineProgress(a, b), combineProgress(b, a)]) {
      expect(both.lessons.l).toEqual({ completedAt: iso(1), score: 2, total: 4 });
      expect(both.cards.c.lapses).toBe(1);
    }
  });
});

describe('the XP ledger', () => {
  it('counts a shared history from before 0.6.0 once', () => {
    // Version 0.5.0: the phone started from the laptop's backup, then both went on separately.
    const laptop = withLedger({ ...initialData(), xp: 180, dailyXp: { [key(1)]: 100, [key(2)]: 50, [key(4)]: 30 } });
    const phone = withLedger({ ...initialData(), xp: 170, dailyXp: { [key(1)]: 100, [key(2)]: 50, [key(3)]: 20 } });
    expect(Object.keys(laptop.ledger)).toEqual([EARLIER]);
    const both = combineProgress(laptop, phone);
    expect(both.dailyXp).toEqual({ [key(1)]: 100, [key(2)]: 50, [key(3)]: 20, [key(4)]: 30 });
    expect(both.xp).toBe(200);
  });

  it('accounts for XP that an older version of the app added', () => {
    const d = withLedger({ ...initialData(), device: 'me', xp: 75, dailyXp: { [key(1)]: 40, [key(2)]: 30 }, ledger: { me: { [key(1)]: 25 }, other: { [key(1)]: 10 } } });
    expect(d.ledger).toEqual({ me: { [key(1)]: 30, [key(2)]: 30, [UNDATED]: 5 }, other: { [key(1)]: 10 } });
    expect(ledgerTotals(d.ledger)).toEqual({ xp: 75, dailyXp: { [key(1)]: 40, [key(2)]: 30 } });
    expect(withLedger(d)).toBe(d);
  });
});

describe('project files and drafts', () => {
  const work = (files: Record<string, string>, updatedAt: string, more: Partial<ProjectWork> = {}): Record<string, ProjectWork> => ({ p: { files, writeup: {}, results: {}, updatedAt, ...more } });
  const facts = (passed: Record<string, { here: number; other: number }> = {}): FileFacts => ({ starter: () => 'starter', passed: (_, path) => passed[path] ?? { here: 0, other: 0 } });

  it('never lets an untouched file replace real work, even if it is newer', () => {
    // Opening a project creates its files, so the phone's copy is newer but empty.
    const both = combineWork(work({ 'a.py': 'my code', 'b.py': 'starter' }, iso(1)), work({ 'a.py': 'starter', 'b.py': 'theirs' }, iso(9)), facts());
    expect(both.p.files).toEqual({ 'a.py': 'my code', 'b.py': 'theirs' });
    expect(both.p.updatedAt).toBe(iso(9));
  });

  it('prefers the version that passes, then the newer one', () => {
    const here = work({ 'a.py': 'passes', 'b.py': 'older' }, iso(1), { writeup: { intro: 'mine', end: '' }, results: { 'r.txt': 'old', 'x.txt': '1' } });
    const other = work({ 'a.py': 'broken', 'b.py': 'newer' }, iso(2), { writeup: { intro: ' ', end: 'theirs' }, results: { 'r.txt': 'new' } });
    const both = combineWork(here, other, facts({ 'a.py': { here: 1, other: 0 } }));
    expect(both.p.files).toEqual({ 'a.py': 'passes', 'b.py': 'newer' });
    expect(both.p.writeup).toEqual({ intro: 'mine', end: 'theirs' });
    expect(both.p.results).toEqual({ 'r.txt': 'new', 'x.txt': '1' });
    const flipped = combineWork(other, here, facts({ 'a.py': { here: 0, other: 1 } }));
    expect(flipped).toEqual(both);
  });

  it('keeps this device’s drafts unless only the other one passed', () => {
    expect(combineDrafts({ a: '1', b: '2' }, { b: 'x', c: 'y', a: 'z' }, { here: {}, other: { b: iso(1) } })).toEqual({ a: '1', b: 'x', c: 'y' });
    expect(combineDrafts({ b: '2' }, { b: 'x' }, { here: { b: iso(2) }, other: { b: iso(1) } })).toEqual({ b: '2' });
  });
});

describe('the backup file', () => {
  it('comes back as it was, without the device’s own name', () => {
    const rng = new Random(77);
    for (let i = 0; i < 50; i++) {
      const d = randomProgress(rng, 'phone');
      d.profile = { ...d.profile, name: 'Zoë 🦊', onboarded: true };
      d.notes = { l: { text: 'x < y & "z"', updatedAt: iso(1) } };
      const json = writeBackup(d, { p: { files: { 'a.py': 'print(1)' }, writeup: {}, results: {}, updatedAt: iso(2) } }, { x1: 'code' }, new Date(iso(3)));
      expect(json).not.toContain('"device"');
      const back = readBackup(json)!;
      expect(back.progress).toEqual({ ...d, device: '' });
      expect(back.work.p.files).toEqual({ 'a.py': 'print(1)' });
      expect([back.drafts, back.exportedAt]).toEqual([{ x1: 'code' }, iso(3)]);
    }
  });

  it('reads files from the first release', () => {
    const { lessons, quiz, problems, exercises, cards, labs, achievements, napkin, doctor, streak, profile } = initialData();
    const old = {
      app: 'aimlify',
      exportedAt: iso(1),
      data: {
        schema: 1,
        profile: { ...profile, name: 'Ada', onboarded: true },
        xp: 90,
        dailyXp: { [key(1)]: 90 },
        lessons: { ...lessons, vectors: { completedAt: iso(1), score: 2, total: 3 } },
        ...{ quiz, problems, exercises, cards, labs, achievements, napkin, doctor, streak },
        cardReviews: 0,
        mock: { sessions: 1, best: 3, history: [{ at: iso(1), score: 3, total: 6 }] },
        drills: { gauntlet: { games: 1, best: 5, bestStreak: 2 }, shapes: { games: 0, best: 0 } },
        settings: { theme: 'light', sound: false, reduceMotion: false, confetti: true },
      },
    };
    const back = readBackup(`\uFEFF${JSON.stringify(old)}`)!;
    expect(back.progress.profile.name).toBe('Ada');
    expect(back.progress.ledger).toEqual({ [EARLIER]: { [key(1)]: 90 } });
    expect(back.progress.settings).toMatchObject({ theme: 'light', sound: false, reminders: false, reminderTime: '19:00' });
    expect([back.progress.exams, back.progress.notes, back.work, back.drafts]).toEqual([{}, {}, {}, {}]);
  });

  it('refuses other files', () => {
    for (const json of ['', 'hello', '[]', 'null', '{"app":"other","data":{"xp":1}}', '{"app":"aimlify"}', '{"app":"aimlify","data":{"xp":"lots"}}']) expect(readBackup(json)).toBeNull();
  });

  it('leaves out damaged records instead of failing', () => {
    const d = readProgress({
      xp: 10,
      dailyXp: { [key(1)]: 10, yesterday: 5, [key(2)]: -4, [key(3)]: null },
      lessons: { ok: { completedAt: iso(1), score: 1, total: 2 }, a: null, b: 5, c: { score: 2 } },
      quiz: [1, 2],
      problems: { p: { status: 'exploded', attempts: 'x' } },
      cards: { c: { box: 99, due: 'soon' }, d: { box: 99, due: key(4), reviews: 1, lapses: 0 } },
      napkin: null,
      mock: { history: [{ score: 2 }, 'x', { at: iso(1), score: 2, total: 6 }] },
      exams: { t: { attempts: 'none', seen: [1, 'q'], best: 60 } },
      projects: { p: { steps: { s: 5, t: iso(2) } } },
      streak: { current: 3, best: 'x', lastDate: 'never' },
      settings: { theme: 'pink', reminderTime: '25:99' },
      ledger: { me: { [key(1)]: 'ten' }, you: 7 },
    });
    expect(Object.keys(d.lessons)).toEqual(['ok']);
    expect(d.dailyXp).toEqual({ [key(1)]: 10 });
    expect(d.quiz).toEqual({});
    expect(d.problems.p).toEqual({ status: 'attempted', attempts: 0, hints: 0 });
    expect(d.cards).toEqual({ d: { box: 6, due: key(4), reviews: 1, lapses: 0 } });
    expect(d.mock.history).toHaveLength(1);
    expect(d.exams.t).toEqual({ attempts: [], best: 60, seen: ['q'] });
    expect(d.projects.p.steps).toEqual({ t: iso(2) });
    expect(d.streak).toEqual({ current: 3, best: 0, lastDate: null });
    expect(d.settings).toMatchObject({ theme: 'dark', reminderTime: '19:00' });
    expect(ledgerTotals(d.ledger).xp).toBe(10);
  });

  it('leaves out dates nobody can read', () => {
    const d = readProgress({
      profile: { name: 'Ada', createdAt: 'once' },
      lessons: { ok: { completedAt: iso(1), score: 1, total: 2 }, bad: { completedAt: 'soon', score: 1, total: 2 } },
      problems: { p: { status: 'solved', attempts: 1, hints: 0, solvedAt: '2026-13-45', xp: 20 } },
      exercises: { ok: iso(1), bad: 'yes' },
      labs: { ok: '2026-11-02T09:00:00Z', bad: 'Invalid Date' },
      napkin: { history: [{ at: 'x', score: 2 }, { at: iso(2), score: 3 }] },
      exams: { t: { attempts: [{ at: '', score: 80 }, { at: iso(3), score: 90 }], best: 90, passedAt: 'last week', seen: [] } },
      projects: { p: { steps: { s: iso(2), bad: 'done' }, startedAt: 'then', completedAt: 'now', exportedAt: iso(4) } },
      notes: { l: { text: 'Keep me', updatedAt: 'a while ago' } },
      placement: { at: 'today', correct: 3, total: 9 },
    });
    expect(Object.keys(d.lessons)).toEqual(['ok']);
    expect(d.problems.p).toEqual({ status: 'solved', attempts: 1, hints: 0, xp: 20 });
    expect(d.exercises).toEqual({ ok: iso(1) });
    // Other spellings of a date become the app's own, because dates are compared as text.
    expect(d.labs).toEqual({ ok: '2026-11-02T09:00:00.000Z' });
    expect(d.napkin.history.map((h) => h.at)).toEqual([iso(2)]);
    expect(d.exams.t.attempts.map((a) => a.at)).toEqual([iso(3)]);
    expect(d.exams.t).not.toHaveProperty('passedAt');
    expect(d.projects.p).toMatchObject({ steps: { s: iso(2) }, exportedAt: iso(4) });
    expect(d.projects.p).not.toHaveProperty('completedAt');
    // A note is worth keeping without its date.
    expect(d.notes.l).toEqual({ text: 'Keep me', updatedAt: '' });
    expect(d.placement).toBeNull();
    for (const at of [d.profile.createdAt, d.projects.p.startedAt]) expect(new Date(at).getTime()).toBeGreaterThan(0);
    expect(readBackup('{"app":"aimlify","exportedAt":"never","data":{"xp":1}}')?.exportedAt).toBe('');
  });

  it('starts with something usable even from nonsense', () => {
    for (const v of [null, undefined, 5, 'x', [], { profile: 3, streak: [], rounds: 'x', loops: { history: [{ at: iso(1), rounds: 3 }] } }]) expect(() => readProgress(v)).not.toThrow();
  });
});

describe('importing into the app', () => {
  const saved = new Map<string, string>();
  beforeEach(() => {
    configureFx({ sound: false, motion: false, confetti: false });
    saved.clear();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => saved.get(k) ?? null,
      setItem: (k: string, v: string) => void saved.set(k, v),
      removeItem: (k: string) => void saved.delete(k),
      key: (i: number) => [...saved.keys()][i] ?? null,
      get length() {
        return saved.size;
      },
    });
    resetEverything();
  });

  const start = (name: string) => useProgress.getState().completeOnboarding({ name, avatar: '🤖', experience: 'some', role: 'curious', dailyGoal: 50 });
  /** Runs `use` as another device would, and returns the file it exports. */
  const elsewhere = (use: () => void, from?: string) => {
    const here = { p: { ...useProgress.getState() }, w: useWorkspace.getState().work, s: new Map(saved) };
    resetEverything();
    if (from) importBackup(readBackup(from)!, 'replace');
    use();
    const file = exportBackup();
    useProgress.setState(here.p);
    useWorkspace.setState({ work: here.w });
    saved.clear();
    for (const [k, v] of here.s) saved.set(k, v);
    return file;
  };

  it('records every bit of XP in the ledger', () => {
    start('Sam');
    useProgress.getState().awardXp(30, 'x');
    useProgress.getState().awardXp(12, 'y');
    const s = useProgress.getState();
    expect(s.device).toMatch(/^[0-9a-f]{12}$/);
    expect(s.ledger).toEqual({ [s.device]: s.dailyXp });
    expect(ledgerTotals(s.ledger).xp).toBe(s.xp);
  });

  it('follows a learner back and forth between a computer and a phone', () => {
    start('Sam');
    useProgress.getState().visitLab('gradient-descent');
    useProgress.getState().setNote('vectors', 'From the computer');
    saved.set('am-code:x1', 'computer code');
    const computerXp = useProgress.getState().xp;
    const first = exportBackup();

    // The phone starts from the computer's file, then learns something new.
    let phoneXp = 0;
    const second = elsewhere(() => {
      expect(useProgress.getState().xp).toBe(computerXp);
      expect(useProgress.getState().profile.name).toBe('Sam');
      expect(saved.get('am-code:x1')).toBe('computer code');
      expect(undoableImport()).toBeNull();
      useProgress.getState().visitLab('attention');
      phoneXp = useProgress.getState().xp - computerXp;
      expect(Object.keys(useProgress.getState().ledger)).toHaveLength(2);
    }, first);
    expect(phoneXp).toBeGreaterThan(0);

    // Meanwhile the computer goes on too; then the phone's file arrives.
    useProgress.getState().visitLab('tokenizer');
    const before = useProgress.getState().xp;
    importBackup(readBackup(second)!, 'combine');
    let s = useProgress.getState();
    expect(Object.keys(s.labs).sort()).toEqual(['attention', 'gradient-descent', 'tokenizer']);
    const afterFirst = s.xp;
    expect(afterFirst).toBeGreaterThanOrEqual(before + phoneXp);
    expect(nothingNew(readBackup(second)!)).toBe(true);
    expect(nothingNew(readBackup(first)!)).toBe(true);
    importBackup(readBackup(second)!, 'combine');
    s = useProgress.getState();
    expect(s.xp).toBe(afterFirst);
    expect(ledgerTotals(s.ledger)).toEqual({ xp: s.xp, dailyXp: s.dailyXp });
  });

  it('gives the bonus for achievements it completes without counting today as a study day', () => {
    start('Sam');
    const lessonIds = Array.from({ length: 30 }, (_, i) => `l${i}`);
    const data = { ...initialData(), ...ledgerTotals({ a: { [key(1)]: 500 } }), ledger: { a: { [key(1)]: 500 } } };
    data.lessons = Object.fromEntries(lessonIds.map((id) => [id, { completedAt: iso(1), score: 1, total: 2 }]));
    data.streak = { current: 1, best: 1, lastDate: key(1) };
    const unlocked = importBackup({ progress: data, work: {}, drafts: {} }, 'combine');
    const s = useProgress.getState();
    expect(unlocked).toBeGreaterThan(0);
    expect(Object.keys(s.achievements)).toHaveLength(unlocked);
    expect(s.xp).toBeGreaterThan(500);
    expect([s.dailyXp, s.streak]).toEqual([{ [key(1)]: 500 }, { current: 1, best: 1, lastDate: key(1) }]);
    expect(ledgerTotals(s.ledger)).toEqual({ xp: s.xp, dailyXp: s.dailyXp });
    expect(s.settleAchievements()).toBe(0);
  });

  it('keeps the undo copy in memory when storage is full', () => {
    start('Sam');
    const setItem = localStorage.setItem;
    localStorage.setItem = (k, v) => {
      if (k === 'aimlify-before-import') throw new Error('QuotaExceededError');
      setItem(k, v);
    };
    importBackup(readBackup(elsewhere(() => start('Other')))!, 'replace');
    expect([useProgress.getState().profile.name, saved.has('aimlify-before-import')]).toEqual(['Other', false]);
    expect(undoImport()).toBe(true);
    expect(useProgress.getState().profile.name).toBe('Sam');
  });

  it('can undo an import, also after a restart', () => {
    start('Sam');
    useProgress.getState().visitLab('gradient-descent');
    useWorkspace.getState().setFile('minigrad', 'a.py', 'mine');
    saved.set('am-code:x1', 'mine');
    const before = tallyHere();
    const device = useProgress.getState().device;
    const file = elsewhere(() => {
      start('Other');
      useProgress.getState().visitLab('attention');
      useWorkspace.getState().setFile('minigrad', 'a.py', 'theirs');
      saved.set('am-code:x1', 'theirs');
      saved.set('am-code:x2', 'theirs');
    });
    importBackup(readBackup(file)!, 'replace');
    const s = useProgress.getState();
    expect([s.profile.name, s.device, Object.keys(s.labs)]).toEqual(['Other', device, ['attention']]);
    expect(useWorkspace.getState().work.minigrad.files['a.py']).toBe('theirs');
    expect(saved.get('am-code:x2')).toBe('theirs');
    expect(undoableImport()).not.toBeNull();
    expect(undoImport()).toBe(true);
    expect([useProgress.getState().profile.name, useProgress.getState().device]).toEqual(['Sam', device]);
    expect(tallyHere()).toEqual(before);
    expect(useWorkspace.getState().work.minigrad.files['a.py']).toBe('mine');
    expect([saved.get('am-code:x1'), saved.has('am-code:x2')]).toEqual(['mine', false]);
    expect([undoableImport(), undoImport()]).toEqual([null, false]);
  });

  it('keeps reminders with the phone they were set on', () => {
    start('Sam');
    const file = elsewhere(() => {
      start('Sam');
      useProgress.getState().setSettings({ reminders: true, reminderTime: '07:30', theme: 'light' });
    });
    importBackup(readBackup(file)!, 'replace');
    expect(useProgress.getState().settings).toMatchObject({ reminders: false, reminderTime: '19:00', theme: 'light' });
  });

  it('chooses between real project files by their tests and starters', () => {
    const project = projects.find((p) => p.id === 'minigrad')!;
    const [one, two] = project.steps;
    start('Sam');
    useWorkspace.getState().ensure('minigrad', editableStarters(project));
    useWorkspace.getState().setFile('minigrad', one.file, '# passes here');
    useProgress.getState().startProject('minigrad');
    useProgress.getState().passProjectStep('minigrad', one.id, 10, one.title);
    const file = elsewhere(() => {
      start('Sam');
      useWorkspace.getState().ensure('minigrad', editableStarters(project));
      useWorkspace.getState().setFile('minigrad', one.file, '# half done, but newer');
      if (two.file !== one.file) useWorkspace.getState().setFile('minigrad', two.file, '# only written there');
    });
    importBackup(readBackup(file)!, 'combine');
    const { files } = useWorkspace.getState().work.minigrad;
    expect(files[one.file]).toBe('# passes here');
    if (two.file !== one.file) expect(files[two.file]).toBe('# only written there');
  });

  it('resets everything, including the copy kept for undo', () => {
    start('Sam');
    saved.set('am-code:x1', 'code');
    importBackup(readBackup(elsewhere(() => start('Other')))!, 'replace');
    resetEverything();
    expect(useProgress.getState().profile.onboarded).toBe(false);
    expect([saved.has('am-code:x1'), saved.has('aimlify-before-import'), undoableImport()]).toEqual([false, false, null]);
  });
});
