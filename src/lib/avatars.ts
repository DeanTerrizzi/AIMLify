/**
 * Profile avatars, grouped for the picker. People emoji (`tone: true`) accept a skin-tone modifier.
 * The chosen avatar is stored as the final emoji string, so older profiles keep working.
 */
export interface AvatarGroup {
  id: string;
  label: string;
  avatars: { emoji: string; tone?: boolean }[];
}

const people = (list: string) => [...list.split(' ')].map((emoji) => ({ emoji, tone: true }));
const things = (list: string) => [...list.split(' ')].map((emoji) => ({ emoji }));

export const AVATAR_GROUPS: AvatarGroup[] = [
  { id: 'space', label: 'Space', avatars: [...people('🧑‍🚀 👩‍🚀 👨‍🚀'), ...things('👽 🛸 🚀 🛰️ 🪐 🌙 ☄️ ⭐ 🌌')] },
  { id: 'people', label: 'People', avatars: people('🧑‍💻 👩‍💻 👨‍💻 🧑‍🔬 👩‍🔬 👨‍🔬 🧑‍🎓 👩‍🎓 👨‍🎓 🧑‍💼 👩‍💼 👨‍💼 🧑‍🏫 🦸 🧙 🕵️') },
  { id: 'animals', label: 'Animals', avatars: things('🦊 🐂 🐻 🦉 🐼 🐯 🦁 🐺 🐨 🐸 🐙 🦄 🦅 🐬 🐧 🐢 🦈 🐝') },
  { id: 'fun', label: 'Fun', avatars: things('🤖 🧠 🎲 ♟️ 💎 📈 🧮 ⚡ 🔥 🎯 🃏 👾 🎧 ☕ 🌈 🍀') },
];

/** Default skin tone first, then the five Fitzpatrick modifiers (light to dark). */
export const SKIN_TONES = ['', '\u{1F3FB}', '\u{1F3FC}', '\u{1F3FD}', '\u{1F3FE}', '\u{1F3FF}'];
export const SKIN_TONE_NAMES = ['Default', 'Light', 'Medium-light', 'Medium', 'Medium-dark', 'Dark'];

const MODIFIERS = /[\u{1F3FB}-\u{1F3FF}]/u;

/** Apply a skin tone to a person emoji: the modifier goes right after the first code point. */
export function withTone(emoji: string, tone: string): string {
  if (!tone) return emoji;
  const [first, ...rest] = [...emoji];
  // A modifier replaces the emoji-presentation selector (as in 🕵️ → 🕵🏽).
  if (rest[0] === '️') rest.shift();
  return first + tone + rest.join('');
}

/** The skin tone used in an avatar, or '' for the default. */
export function toneOf(avatar: string): string {
  return avatar.match(MODIFIERS)?.[0] ?? '';
}

/** An avatar with its skin tone and presentation selectors removed, for comparisons. */
export function avatarBase(avatar: string): string {
  return avatar.replace(/[\u{1F3FB}-\u{1F3FF}️]/gu, '');
}

/** Every avatar on offer, in its default tone. */
export const ALL_AVATARS = AVATAR_GROUPS.flatMap((g) => g.avatars.map((a) => a.emoji));
