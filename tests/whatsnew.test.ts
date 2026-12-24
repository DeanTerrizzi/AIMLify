import { describe, expect, it } from 'vitest';
import pkg from '../package.json?raw';
import { lessons } from '@/content';
import { examByTrack } from '@/content/exams';
import { projectById } from '@/content/projects';
import { labById } from '@/widgets/registry';
import { compareVersions, newestAdded, RELEASES, whatsNewStep, type ReleaseHighlights } from '@/content/releases';

const note = (version: string): ReleaseHighlights => ({ version, name: version, summary: '', highlights: [], start: { default: '/' } });
const notes = [note('0.5.0'), note('0.7.0')];

describe("what's new after an update", () => {
  it('compares versions numerically', () => {
    expect(compareVersions('0.10.0', '0.9.3')).toBeGreaterThan(0);
    expect(compareVersions('1.0.0', '1.0')).toBe(0);
    expect(compareVersions('0.4.2', '0.5.0')).toBeLessThan(0);
  });

  it('shows nothing on a first launch or a relaunch, and remembers downgrades', () => {
    expect(whatsNewStep(null, '0.5.0', notes).kind).toBe('remember');
    expect(whatsNewStep('0.5.0', '0.5.0', notes).kind).toBe('none');
    expect(whatsNewStep('0.6.0', '0.5.0', notes).kind).toBe('remember');
  });

  it('shows the card for a feature release', () => {
    const step = whatsNewStep('0.4.0', '0.5.0', notes);
    expect(step.kind === 'card' && step.release.version).toBe('0.5.0');
  });

  it('after skipping releases, shows the newest highlights since the last version seen', () => {
    const step = whatsNewStep('0.3.0', '0.7.2', notes);
    expect(step.kind === 'card' && step.release.version).toBe('0.7.0');
    const viaFix = whatsNewStep('0.4.0', '0.5.1', notes);
    expect(viaFix.kind === 'card' && viaFix.release.version).toBe('0.5.0');
  });

  it('gives bug-fix releases a quiet notice', () => {
    expect(whatsNewStep('0.5.0', '0.5.1', notes).kind).toBe('toast');
  });

  it('flags only content from the newest release as new', () => {
    expect(newestAdded([{ added: '0.1.0' }, {}])).toBeNull();
    expect(newestAdded([{ added: '0.3.0' }, { added: '0.10.0' }, {}])).toBe('0.10.0');
  });
});

describe('release highlights', () => {
  const { version } = JSON.parse(pkg) as { version: string };

  it('every feature release has highlights', () => {
    if (/^\d+\.\d+\.0$/.test(version)) expect(RELEASES.map((r) => r.version)).toContain(version);
  });

  it('highlights are short and "Show me" opens a real page', () => {
    const ids = new Set(lessons.map((l) => l.id));
    for (const r of RELEASES) {
      expect(r.highlights.length).toBeGreaterThanOrEqual(3);
      expect(r.highlights.length).toBeLessThanOrEqual(4);
      for (const to of Object.values(r.start)) {
        const lesson = /^\/lesson\/(.+)$/.exec(to ?? '');
        if (lesson) expect(ids.has(lesson[1]), to).toBe(true);
        const project = /^\/projects\/([^/]+)/.exec(to ?? '');
        if (project) expect(projectById[project[1]], to).toBeDefined();
        const exam = /^\/exams\/([^/]+)/.exec(to ?? '');
        if (exam) expect(examByTrack[exam[1]], to).toBeDefined();
        const lab = /^\/labs\/([^/]+)/.exec(to ?? '');
        if (lab) expect(labById[lab[1]], to).toBeDefined();
      }
    }
  });
});
