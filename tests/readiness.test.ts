import { describe, expect, it } from 'vitest';
import { lessons, problems } from '../src/content';
import { projectById } from '../src/content/projects';
import { levelFor, PARTS, readinessFor, unknownSpecReferences } from '../src/lib/readiness';
import { ROLES } from '../src/lib/roles';
import { initialData, type ProgressData } from '../src/store/progress';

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
    for (const l of lessons) s.lessons[l.id] = { completedAt: 'x', score: l.questions.length, total: l.questions.length };
    for (const p of problems) s.problems[p.id] = { status: 'solved', attempts: 1, hints: 0 };
    for (const t of ['input-layer', 'hidden-layers', 'the-forge', 'latent-space', 'output-layer']) s.exams[t] = { attempts: [], best: 95, seen: [], passedAt: 'x' };
    for (const id of Object.keys(projectById)) s.projects[id] = { steps: {}, hints: {}, startedAt: 'x', completedAt: 'x' };
    s.mock.history = ROLES.map((r) => ({ at: 'x', score: 5, total: 5, role: r.id }));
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
    expect(readinessFor(s, 'infra').parts.interviews).toBeCloseTo(0.7);
    expect(readinessFor(s, 'researcher').parts.interviews).toBe(0);
    s.mock.history = [{ at: 'x', score: 4, total: 5 }];
    expect(readinessFor(s, 'researcher').parts.interviews).toBeCloseTo(0.7 * 0.8 * 0.75);
  });

  it('labels levels', () => {
    expect([0, 19, 20, 45, 65, 80].map(levelFor)).toEqual(['Just getting started', 'Just getting started', 'Building foundations', 'Making real progress', 'Getting interview-ready', 'Interview-ready']);
  });
});
