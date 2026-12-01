import { useState } from 'react';
import { AVATAR_GROUPS, SKIN_TONE_NAMES, SKIN_TONES, avatarBase, toneOf, withTone } from '@/lib/avatars';
import { cn } from '@/lib/util';
import { Segmented } from './ui';

/** Avatar picker with groups and, for people, a skin-tone row. Used in onboarding and Settings. */
export function AvatarPicker({ value, onChange }: { value: string; onChange: (avatar: string) => void }) {
  const base = avatarBase(value);
  const [group, setGroup] = useState(() => AVATAR_GROUPS.find((g) => g.avatars.some((a) => avatarBase(a.emoji) === base))?.id ?? AVATAR_GROUPS[0].id);
  const [tone, setTone] = useState(() => toneOf(value));
  const current = AVATAR_GROUPS.find((g) => g.id === group) ?? AVATAR_GROUPS[0];
  const toneable = current.avatars.some((a) => a.tone);

  const pickTone = (t: string) => {
    setTone(t);
    // Re-tone the current avatar if it's a person.
    const person = AVATAR_GROUPS.flatMap((g) => g.avatars).find((a) => a.tone && avatarBase(a.emoji) === base);
    if (person) onChange(withTone(person.emoji, t));
  };

  return (
    <div>
      <div className="flex justify-center">
        <Segmented size="sm" value={group} onChange={setGroup} options={AVATAR_GROUPS.map((g) => ({ value: g.id, label: g.label }))} />
      </div>
      <div className="mt-3 grid grid-cols-6 gap-2 sm:grid-cols-8" role="group" aria-label={`${current.label} avatars`}>
        {current.avatars.map((a) => {
          const emoji = a.tone ? withTone(a.emoji, tone) : a.emoji;
          const selected = avatarBase(a.emoji) === base;
          return (
            <button
              key={a.emoji}
              type="button"
              onClick={() => onChange(emoji)}
              aria-pressed={selected}
              aria-label={`Avatar ${emoji}`}
              className={cn(
                'grid aspect-square place-items-center rounded-2xl border text-3xl transition-all',
                selected ? 'scale-105 border-brand bg-violet-500/15 ring-2 ring-violet-400/40' : 'border-line bg-surface hover:-translate-y-0.5',
              )}
            >
              {emoji}
            </button>
          );
        })}
      </div>
      {toneable && (
        <div className="mt-3 flex items-center justify-center gap-1.5" role="group" aria-label="Skin tone">
          {SKIN_TONES.map((t, i) => (
            <button
              key={t || 'default'}
              type="button"
              onClick={() => pickTone(t)}
              aria-pressed={tone === t}
              aria-label={`${SKIN_TONE_NAMES[i]} skin tone`}
              className={cn('grid h-10 w-10 place-items-center rounded-full border text-xl transition-all', tone === t ? 'border-brand bg-violet-500/15 ring-2 ring-violet-400/40' : 'border-line bg-surface')}
            >
              {withTone('✋', t)}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
