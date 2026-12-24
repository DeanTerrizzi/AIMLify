import { describe, expect, it } from 'vitest';
import { lessons, moduleById, problems } from '../src/content';
import { PROBLEM_TOPICS, ROLE_FOCUS } from '../src/content/curriculum';
import { examByTrack } from '../src/content/exams';
import { projectById } from '../src/content/projects';
import { levelFor, PARTS, readinessFor, ROLE_SPECS, unknownSpecReferences } from '../src/lib/readiness';
import { ROLES } from '../src/lib/roles';
import { initialData } from '../src/store/initial';
import type { ProgressData } from '../src/store/progress';

const fresh = (): ProgressData => initialData();

describe('readiness', () => {
  it('only references modules, topics, exams and projects that exist', () => {
    expect(unknownSpecReferences()).toEqual([]);
  });

  it('weights the parts to 100', () => {
    expect(PARTS.reduce((a, p) => a + p.weight, 0)).toBe(100);
  });

  it('starts at zero for a new learner, with next steps', () => {
    for (const role of ROLES) {
      const r = readinessFor(fresh(), role.id);
      expect(r.score, role.id).toBe(0);
      expect(r.level).toBe('Just getting started');
      expect(r.next.length, role.id).toBe(3);
      expect(new Set(r.next.map((n) => n.part)).size, role.id).toBe(3);
    }
  });

  it('reaches 100 when everything is done', () => {
    const s = fresh();
    for (const l of lessons) s.lessons[l.id] = { completedAt: 'x', score: l.questionIds.length, total: l.questionIds.length };
    for (const p of problems) s.problems[p.id] = { status: 'solved', attempts: 1, hints: 0 };
    for (const t of Object.keys(examByTrack)) s.exams[t] = { attempts: [], best: 95, seen: [], passedAt: 'x' };
    for (const id of Object.keys(projectById)) s.projects[id] = { steps: {}, hints: {}, startedAt: 'x', completedAt: 'x' };
    s.mock.history = ROLES.map((r) => ({ at: 'x', score: 5, total: 5, role: r.id }));
    s.loops.history = ROLES.map((r) => ({ at: 'x', role: r.id, score: 100, rounds: [] }));
    s.rounds.history = [1, 2].map(() => ({ at: 'x', format: 'mixed', solved: 2, total: 2, seconds: 600 }));
    s.napkin.best.sprint = 20;
    s.doctor.best = 8;
    s.drills.gauntlet.bestStreak = 20;
    s.drills.shapes.best = 20;
    for (const role of ROLES) {
      const r = readinessFor(s, role.id);
      expect(r.score, role.id).toBe(100);
      expect(r.level).toBe('Interview-ready');
      expect(r.next).toEqual([]);
    }
  });

  it('rewards the work that matters for each role', () => {
    const s = fresh();
    s.projects['ask-the-docs'] = { steps: {}, hints: {}, startedAt: 'x', completedAt: 'x' };
    const ai = readinessFor(s, 'ai-engineer').score;
    const research = readinessFor(s, 'researcher').score;
    expect(ai).toBeGreaterThan(research);
    expect(readinessFor(s, 'researcher').parts.projects).toBe(0);
  });

  it('counts mock interviews for the right role, and mixed ones partly', () => {
    const s = fresh();
    s.mock.history = [{ at: 'x', score: 5, total: 5, role: 'infra' }];
    expect(readinessFor(s, 'infra').parts.interviews).toBeCloseTo(0.35);
    expect(readinessFor(s, 'researcher').parts.interviews).toBe(0);
    s.mock.history = [{ at: 'x', score: 4, total: 5 }];
    expect(readinessFor(s, 'researcher').parts.interviews).toBeCloseTo(0.35 * 0.8 * 0.75);
  });

  it('counts interview loops only for their own role, and needs two good coding rounds', () => {
    const s = fresh();
    s.loops.history = [{ at: 'x', role: 'ai-engineer', score: 80, rounds: [] }, { at: 'y', role: 'ai-engineer', score: 60, rounds: [] }];
    expect(readinessFor(s, 'ai-engineer').parts.interviews).toBeCloseTo(0.35 * 0.8);
    expect(readinessFor(s, 'ml-engineer').parts.interviews).toBe(0);
    s.loops.history = [];
    s.rounds.history = [{ at: 'x', format: 'ml', solved: 2, total: 2, seconds: 900 }];
    expect(readinessFor(s, 'researcher').parts.interviews).toBeCloseTo(0.15 * 0.5);
    s.rounds.history.push({ at: 'y', format: 'ml', solved: 1, total: 2, seconds: 900 });
    expect(readinessFor(s, 'researcher').parts.interviews).toBeCloseTo(0.15 * 0.75);
  });

  it('names only real modules and topics in the role focus lists', () => {
    const topics = new Set(PROBLEM_TOPICS.map((t) => t.id));
    for (const [role, focus] of Object.entries(ROLE_FOCUS)) {
      for (const id of focus.modules) expect(moduleById[id], `${role}: ${id}`).toBeTruthy();
      for (const id of focus.topics) expect(topics.has(id), `${role}: ${id}`).toBe(true);
    }
  });

  it('counts every track exam towards at least one role', () => {
    const counted = new Set(ROLES.flatMap((r) => Object.keys(ROLE_SPECS[r.id].exams)));
    expect(Object.keys(examByTrack).filter((t) => !counted.has(t))).toEqual([]);
  });

  it('labels levels', () => {
    expect([0, 19, 20, 45, 65, 80].map(levelFor)).toEqual(['Just getting started', 'Just getting started', 'Building foundations', 'Making real progress', 'Getting interview-ready', 'Interview-ready']);
  });
});
