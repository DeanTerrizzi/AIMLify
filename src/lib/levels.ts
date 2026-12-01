/** XP -> level curve. Level L starts at 40 * (L - 1)^2 XP. */
export function levelFromXp(xp: number): number {
  return Math.floor(Math.sqrt(Math.max(0, xp) / 40)) + 1;
}

export function xpForLevel(level: number): number {
  return 40 * (level - 1) ** 2;
}

export function levelProgress(xp: number) {
  const level = levelFromXp(xp);
  const start = xpForLevel(level);
  const end = xpForLevel(level + 1);
  return { level, start, end, into: xp - start, needed: end - start, fraction: (xp - start) / (end - start) };
}

const RANKS: { level: number; title: string; emoji: string }[] = [
  { level: 1, title: 'Random Init', emoji: '🎲' },
  { level: 3, title: 'Warming Up', emoji: '🌱' },
  { level: 5, title: 'ML Intern', emoji: '📝' },
  { level: 7, title: 'Junior ML Engineer', emoji: '🛠️' },
  { level: 9, title: 'ML Engineer', emoji: '⚙️' },
  { level: 11, title: 'Senior ML Engineer', emoji: '🧠' },
  { level: 13, title: 'Research Engineer', emoji: '🔬' },
  { level: 15, title: 'Staff ML Engineer', emoji: '🏗️' },
  { level: 17, title: 'Research Scientist', emoji: '🧪' },
  { level: 19, title: 'Principal Engineer', emoji: '🛰️' },
  { level: 22, title: 'Head of AI', emoji: '🏛️' },
  { level: 25, title: 'AI Legend', emoji: '🌌' },
];

export function rankFor(level: number) {
  let rank = RANKS[0];
  for (const r of RANKS) if (level >= r.level) rank = r;
  return rank;
}

export function nextRank(level: number) {
  return RANKS.find((r) => r.level > level) ?? null;
}

export const ALL_RANKS = RANKS;
