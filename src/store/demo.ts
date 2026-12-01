/** Seeds a realistic-looking profile for screenshot runs (never used on a real profile). */
import { lessons, problems } from '@/content';
import { configureFx } from '@/lib/fx';
import { addDays, dayKey } from '@/lib/util';
import { useProgress } from './progress';
import { useUI } from './ui';

export function seedDemoProfile() {
  configureFx({ sound: false, motion: true, confetti: false });
  const today = dayKey();
  const dailyXp: Record<string, number> = {};
  const pattern = [60, 95, 40, 120, 75, 0, 85, 110, 55, 90, 70, 130, 65, 80];
  pattern.forEach((v, i) => {
    if (v) dailyXp[addDays(today, -(pattern.length - 1 - i))] = v;
  });
  const done = lessons.slice(0, 17);
  const lessonRecords = Object.fromEntries(
    done.map((l, i) => [l.id, { completedAt: new Date(Date.now() - (17 - i) * 86400000).toISOString(), score: Math.max(0, l.questions.length - (i % 3 === 0 ? 1 : 0)), total: l.questions.length }]),
  );
  const quiz: Record<string, { correct: boolean; firstTry: boolean; attempts: number }> = {};
  for (const l of done) for (const q of l.questions) quiz[q.id] = { correct: true, firstTry: true, attempts: 1 };
  const solved = problems.filter((_, i) => i % 3 === 0).slice(0, 14);
  const problemRecords = Object.fromEntries(solved.map((p) => [p.id, { status: 'solved' as const, attempts: 1, hints: 0, solvedAt: new Date().toISOString(), xp: p.xp }]));

  useProgress.setState({
    profile: { name: 'Alex', avatar: '🤖', experience: 'strong', role: 'ml-engineer', dailyGoal: 60, onboarded: true, createdAt: new Date(Date.now() - 20 * 86400000).toISOString() },
    xp: 2380,
    dailyXp,
    lessons: lessonRecords,
    quiz,
    problems: problemRecords,
    labs: { 'gradient-descent': today, 'nn-playground': today, bayes: today, attention: today, tokenizer: today, 'bias-variance': today },
    streak: { current: 8, best: 12, lastDate: today },
    lastLessonId: lessons[17]?.id ?? null,
    lastSeenVersion: __APP_VERSION__,
    napkin: { best: { sprint: 11 }, history: [] },
    doctor: { games: 4, best: 7, perfect: 1 },
    cardReviews: 64,
    settings: { theme: 'dark', sound: false, reduceMotion: false, confetti: false },
  });
  useProgress.getState().checkAchievements();
  useProgress.setState({ xp: 2380, dailyXp });
  // Keep screenshots clean: no pop-ups from the seeding itself.
  useUI.setState({ toasts: [], levelUp: null });
}
