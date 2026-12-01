import { describe, expect, it } from 'vitest';
import { ALL_AVATARS, avatarBase, SKIN_TONES, toneOf, withTone } from '@/lib/avatars';

describe('avatars', () => {
  it('puts the skin tone right after the person', () => {
    expect(withTone('🧑‍🚀', '\u{1F3FD}')).toBe('🧑🏽‍🚀');
    expect(withTone('👩‍💻', '\u{1F3FE}')).toBe('👩🏾‍💻');
    expect(withTone('🦸', '\u{1F3FB}')).toBe('🦸🏻');
    expect(withTone('🧑‍🚀', '')).toBe('🧑‍🚀');
  });

  it('drops the presentation selector when a tone is added', () => {
    expect(withTone('🕵️', '\u{1F3FF}')).toBe('🕵🏿');
  });

  it('reads the tone back and compares avatars without it', () => {
    expect(toneOf('👨🏼‍🔬')).toBe('\u{1F3FC}');
    expect(toneOf('🦊')).toBe('');
    expect(avatarBase('🕵🏿')).toBe(avatarBase('🕵️'));
    for (const t of SKIN_TONES) expect(avatarBase(withTone('🧑‍🎓', t))).toBe(avatarBase('🧑‍🎓'));
  });

  it('offers every avatar from earlier versions, so existing profiles still match', () => {
    for (const old of ['🧑‍🚀', '👩‍🚀', '👨‍🚀', '🦊', '🐂', '🦉', '🐼', '🤖', '🧠', '🚀', '🪐', '🎲']) expect(ALL_AVATARS).toContain(old);
    expect(new Set(ALL_AVATARS).size).toBe(ALL_AVATARS.length);
    expect(ALL_AVATARS.length).toBeGreaterThanOrEqual(50);
  });
});
