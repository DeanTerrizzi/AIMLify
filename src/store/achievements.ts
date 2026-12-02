import { tracks } from '@/content';
import { exams } from '@/content/exams';
import { projects } from '@/content/projects';
import { readinessFor } from '@/lib/readiness';
import { ROLES } from '@/lib/roles';
import { LABS } from '@/widgets/registry';
import type { ProgressData } from './progress';

export type Tier = 'bronze' | 'silver' | 'gold' | 'platinum';

export interface AchievementDef {
  id: string;
  title: string;
  description: string;
  icon: string;
  tier: Tier;
  xp: number;
  test(s: ProgressData): boolean;
  /** [current, target] for progress bars. */
  progress?(s: ProgressData): [number, number];
}

const count = (o: Record<string, unknown>) => Object.keys(o).length;
const solved = (s: ProgressData) => Object.values(s.problems).filter((p) => p.status === 'solved').length;
const perfect = (s: ProgressData) => Object.values(s.lessons).filter((l) => l.total > 0 && l.score === l.total).length;
const projectSteps = (s: ProgressData) => Object.values(s.projects).reduce((n, p) => n + Object.keys(p.steps).length, 0);
const projectsDone = (s: ProgressData) => Object.values(s.projects).filter((p) => p.completedAt).length;
const projectsExported = (s: ProgressData) => Object.values(s.projects).filter((p) => p.exportedAt).length;
const examsPassed = (s: ProgressData) => Object.values(s.exams).filter((e) => e.passedAt).length;
const bestExam = (s: ProgressData) => Math.max(0, ...Object.values(s.exams).map((e) => e.best));
const bestReadiness = (s: ProgressData) => Math.max(0, ...ROLES.map((r) => readinessFor(s, r.id).score));
const trackDone = (s: ProgressData, id: string): [number, number] => {
  const t = tracks.find((x) => x.id === id);
  if (!t) return [0, 1];
  const ids = t.modules.flatMap((m) => m.lessons.map((l) => l.id));
  return [ids.filter((x) => s.lessons[x]).length, Math.max(1, ids.length)];
};

const XP_BY_TIER: Record<Tier, number> = { bronze: 10, silver: 25, gold: 50, platinum: 100 };

function milestone(id: string, title: string, description: string, icon: string, tier: Tier, value: (s: ProgressData) => number, target: number): AchievementDef {
  return {
    id,
    title,
    description,
    icon,
    tier,
    xp: XP_BY_TIER[tier],
    test: (s) => value(s) >= target,
    progress: (s) => [Math.min(value(s), target), target],
  };
}

function trackAchievement(id: string, title: string, icon: string, tier: Tier, trackId: string, trackTitle: string): AchievementDef {
  return {
    id,
    title,
    description: `Complete every lesson in ${trackTitle}`,
    icon,
    tier,
    xp: XP_BY_TIER[tier],
    test: (s) => {
      const [done, total] = trackDone(s, trackId);
      return total > 0 && done >= total;
    },
    progress: (s) => trackDone(s, trackId),
  };
}

export const ACHIEVEMENTS: AchievementDef[] = [
  milestone('first-epoch', 'First Epoch', 'Complete your first lesson', '🌱', 'bronze', (s) => count(s.lessons), 1),
  milestone('scholar-10', 'Mini-Batch', 'Complete 10 lessons', '📚', 'silver', (s) => count(s.lessons), 10),
  milestone('scholar-25', 'Converging', 'Complete 25 lessons', '📉', 'gold', (s) => count(s.lessons), 25),
  milestone('scholar-50', 'State of the Art', 'Complete 50 lessons', '🎓', 'platinum', (s) => count(s.lessons), 50),
  trackAchievement('track-input-layer', 'Inputs Normalized', '🧮', 'gold', 'input-layer', 'Input Layer'),
  trackAchievement('track-hidden-layers', 'Deep Learner', '🧠', 'gold', 'hidden-layers', 'Hidden Layers'),
  trackAchievement('track-the-forge', 'Master Smith', '⚒️', 'gold', 'the-forge', 'The Forge'),
  trackAchievement('track-latent-space', 'Latent Explorer', '🌌', 'platinum', 'latent-space', 'Latent Space'),
  trackAchievement('track-output-layer', 'Ready to Ship', '🎯', 'gold', 'output-layer', 'Output Layer'),
  milestone('flawless', 'Zero Loss', 'Ace a lesson quiz on the first try', '💯', 'bronze', perfect, 1),
  milestone('precision', 'Perfect Precision', 'Ace 10 lesson quizzes on the first try', '🎯', 'gold', perfect, 10),
  milestone('solver-1', 'Problem Solver', 'Solve your first practice problem', '🧩', 'bronze', solved, 1),
  milestone('solver-10', 'Puzzle Hunter', 'Solve 10 practice problems', '🕵️', 'silver', solved, 10),
  milestone('solver-50', 'Grandmaster', 'Solve 50 practice problems', '👑', 'gold', solved, 50),
  milestone(
    'deep-end',
    'Into the Deep End',
    'Solve a Hard or Expert problem',
    '🦈',
    'silver',
    (s) => Object.entries(s.problems).filter(([, p]) => p.status === 'solved' && (p.xp ?? 0) >= 30).length,
    1,
  ),
  milestone('streak-3', 'On a Roll', 'Reach a 3-day streak', '🔥', 'bronze', (s) => s.streak.best, 3),
  milestone('streak-7', 'Week Warrior', 'Reach a 7-day streak', '⚔️', 'silver', (s) => s.streak.best, 7),
  milestone('streak-30', 'Unstoppable', 'Reach a 30-day streak', '☄️', 'platinum', (s) => s.streak.best, 30),
  milestone('lab-1', 'Lab Rat', 'Try your first interactive lab', '🧪', 'bronze', (s) => count(s.labs), 1),
  milestone('lab-all', 'Mad Scientist', 'Explore every lab', '⚗️', 'gold', (s) => count(s.labs), LABS.length),
  milestone('code-1', 'Hello, World', 'Pass your first coding exercise', '👋', 'bronze', (s) => count(s.exercises), 1),
  milestone('code-10', 'Tensor Wrangler', 'Pass 10 coding exercises', '💻', 'gold', (s) => count(s.exercises), 10),
  milestone('cards-50', 'Memory Palace', 'Review 50 flashcards', '🧠', 'silver', (s) => s.cardReviews, 50),
  milestone('cards-500', 'Long Context', 'Review 500 flashcards', '🏛️', 'gold', (s) => s.cardReviews, 500),
  milestone('napkin-8', 'Back of the Envelope', 'Score 8+ in a Napkin Math sprint', '✉️', 'silver', (s) => s.napkin.best['sprint'] ?? 0, 8),
  milestone('napkin-14', 'FLOP Counter', 'Score 14+ in a Napkin Math sprint', '🧮', 'gold', (s) => s.napkin.best['sprint'] ?? 0, 14),
  milestone('doctor-1', 'On Call', 'Finish a Training Run Doctor shift', '🩺', 'bronze', (s) => s.doctor.games, 1),
  milestone('doctor-perfect', 'Loss Whisperer', 'Diagnose every run in a Training Run Doctor shift', '🔍', 'gold', (s) => s.doctor.perfect, 1),
  milestone('mock-1', 'Interview Ready', 'Complete a mock interview', '🎤', 'bronze', (s) => s.mock.sessions, 1),
  milestone('gauntlet-10', 'Unbreakable', 'Answer 10 in a row in the Metrics & Probability Gauntlet', '🛡️', 'silver', (s) => s.drills.gauntlet.bestStreak, 10),
  milestone('shapes-15', 'Shape Shifter', 'Get 15 tensor shapes right in one sprint', '🔷', 'silver', (s) => s.drills.shapes.best, 15),
  milestone('project-step-1', 'First Commit', 'Pass the tests on your first project step', '🔨', 'bronze', projectSteps, 1),
  milestone('project-1', 'Portfolio Piece', 'Finish a portfolio project', '📦', 'gold', projectsDone, 1),
  milestone('project-all', 'Full Portfolio', 'Finish every portfolio project', '🗂️', 'platinum', projectsDone, projects.length),
  milestone('export-1', 'Pushed to Main', 'Export a project as a GitHub-ready repo', '🚢', 'silver', projectsExported, 1),
  milestone('exam-1', 'Held-Out Set', 'Pass a track exam', '📝', 'silver', examsPassed, 1),
  milestone('exam-90', 'Top Marks', 'Score 90% or more on a track exam', '🏅', 'gold', bestExam, 90),
  milestone('exam-all', 'Generalizes Well', 'Pass every track exam', '🏆', 'platinum', examsPassed, exams.length),
  milestone('ready-40', 'Real Progress', 'Reach 40 readiness for any role', '🧭', 'silver', bestReadiness, 40),
  milestone('ready-80', 'Interview Season', 'Reach 80 readiness for any role', '💼', 'platinum', bestReadiness, 80),
  milestone('xp-1000', 'Rising Star', 'Earn 1,000 XP', '⭐', 'silver', (s) => s.xp, 1000),
  milestone('xp-5000', 'Scaling Up', 'Earn 5,000 XP', '🚀', 'gold', (s) => s.xp, 5000),
  milestone('xp-10000', 'Frontier', 'Earn 10,000 XP', '🌠', 'platinum', (s) => s.xp, 10000),
];

export const TIER_STYLE: Record<Tier, { label: string; ring: string; bg: string }> = {
  bronze: { label: 'Bronze', ring: 'ring-orange-400/50', bg: 'from-orange-300/30 to-amber-600/20' },
  silver: { label: 'Silver', ring: 'ring-slate-300/60', bg: 'from-slate-200/30 to-slate-500/20' },
  gold: { label: 'Gold', ring: 'ring-yellow-300/70', bg: 'from-yellow-200/40 to-amber-500/25' },
  platinum: { label: 'Platinum', ring: 'ring-fuchsia-300/70', bg: 'from-violet-300/40 to-fuchsia-500/30' },
};
