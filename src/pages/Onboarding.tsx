import { useState } from 'react';
import { ArrowLeft, ArrowRight, CircleCheck, Rocket } from 'lucide-react';
import { useLocation, useNavigate } from 'react-router-dom';
import { AvatarPicker } from '@/components/AvatarPicker';
import { useProgressImport } from '@/components/ImportProgress';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Button } from '@/components/ui';
import { ROLE_FOCUS } from '@/content/curriculum';
import { contentStats, moduleById, tracks } from '@/content';
import { celebrate, playSound } from '@/lib/fx';
import { isMac, openExternal, REPO_URL } from '@/lib/platform';
import { cn } from '@/lib/util';
import { isWebVersion } from '@/lib/web';
import { useProgress, type Experience, type Role } from '@/store/progress';
import { LABS } from '@/widgets/registry';

const EXPERIENCE: { value: Experience; title: string; body: string; emoji: string }[] = [
  { value: 'new', title: 'New to coding', body: 'Curious about AI, but code and math feel unfamiliar.', emoji: '🌱' },
  { value: 'some', title: 'Some coding', body: 'I can write some Python; machine learning is new to me.', emoji: '📗' },
  { value: 'strong', title: 'Software engineer', body: 'I code for a living and want to move into ML or AI.', emoji: '💻' },
  { value: 'pro', title: 'Already in ML', body: 'I want to go deeper into advanced and research topics.', emoji: '🧠' },
];

const ROLES: { value: Role; emoji: string }[] = [
  { value: 'ml-engineer', emoji: '⚙️' },
  { value: 'ai-engineer', emoji: '🤖' },
  { value: 'infra', emoji: '🖥️' },
  { value: 'researcher', emoji: '🔬' },
  { value: 'data-scientist', emoji: '📊' },
  { value: 'curious', emoji: '🔭' },
];

const GOALS = [
  { xp: 30, label: 'Casual', body: '~10 min a day' },
  { xp: 60, label: 'Regular', body: '~20 min a day' },
  { xp: 100, label: 'Serious', body: '~35 min a day' },
  { xp: 160, label: 'Intense', body: 'an hour or more' },
];

export function Onboarding() {
  const complete = useProgress((s) => s.completeOnboarding);
  const navigate = useNavigate();
  // Someone who followed a link to a lesson (browser version) goes on to that lesson.
  const linked = useLocation().pathname !== '/';
  const [step, setStep] = useState(0);
  const [name, setName] = useState('');
  const [avatar, setAvatar] = useState('🤖');
  const [experience, setExperience] = useState<Experience>('new');
  const [role, setRole] = useState<Role>('curious');
  const [dailyGoal, setDailyGoal] = useState(60);
  const imports = useProgressImport();

  const startTrack = experience === 'pro' ? tracks[1] : tracks[0];
  const steps = 5;
  const canNext = step !== 1 || name.trim().length > 0;

  const next = () => {
    playSound('click');
    if (step < steps - 1) setStep(step + 1);
    else {
      complete({ name: name.trim(), avatar, experience, role, dailyGoal });
      celebrate('big');
      if (!linked) navigate(`/learn/${startTrack.id}`);
    }
  };
  const skip = () => complete({ name: '', avatar, experience, role, dailyGoal });

  const bubble = [
    'Hi! I’m Aimi, your guide to AI and machine learning. Ready to build things that learn?',
    'First things first — what should I call you?',
    'How much do you already know? No wrong answers — this just tunes your path.',
    'What’s your dream role? I’ll highlight the modules that matter most for it.',
    'Last one! How much do you want to practise each day?',
  ][step];

  return (
    <div
      className="relative flex h-full flex-col overflow-y-auto"
      style={{ paddingTop: 'var(--safe-area-inset-top, env(safe-area-inset-top))', paddingBottom: 'var(--safe-area-inset-bottom, env(safe-area-inset-bottom))' }}
    >
      {isMac && <div className="drag absolute inset-x-0 top-0 h-8" />}
      <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center px-5 py-10 sm:px-8 sm:py-12">
        <div className="mb-8 flex items-center justify-center gap-2">
          {Array.from({ length: steps }, (_, i) => (
            <span key={i} className={cn('h-2 rounded-full transition-all duration-500', i === step ? 'w-10 bg-brand-gradient' : i < step ? 'w-2 bg-brand' : 'w-2 bg-line-strong')} />
          ))}
        </div>

        <div className="mb-8 flex items-center justify-center gap-5">
          <Mascot size={step === 0 ? 150 : 104} mood={step === 0 ? 'cheer' : step === 2 ? 'think' : 'happy'} />
          <SpeechBubble className="max-w-sm text-base">{bubble}</SpeechBubble>
        </div>

        <div key={step} className="animate-rise">
          {step === 0 && (
            <div className="text-center">
              <h1 className="font-display text-5xl font-bold tracking-tight text-ink">
                Welcome to <span className="text-gradient">AIMLify</span>
              </h1>
              <p className="mx-auto mt-4 max-w-xl text-lg text-muted">
                From your first line of NumPy to transformers, GPUs and research — {contentStats.lessons} interactive lessons, {LABS.length} hands-on labs, {contentStats.problems}+ interview problems, all in one place.
              </p>
              <div className="mx-auto mt-8 grid max-w-xl grid-cols-2 gap-3 sm:grid-cols-4">
                {tracks.map((t) => (
                  <div key={t.id} className="card p-3 text-center">
                    <div className={cn('mx-auto mb-2 h-2 w-10 rounded-full bg-gradient-to-r', t.theme.gradient)} />
                    <div className="text-sm font-bold text-ink">{t.title}</div>
                    <div className="text-xs text-muted">{t.level}</div>
                  </div>
                ))}
              </div>
              {isWebVersion && (
                <p className="mx-auto mt-6 max-w-md text-sm text-muted">
                  Nothing to install and no account: your progress is saved in this browser. There’s also a{' '}
                  <button type="button" className="font-semibold text-brand-ink hover:underline" onClick={() => openExternal(`${REPO_URL}/releases/latest`)}>
                    free app
                  </button>{' '}
                  for Mac, Windows, Linux and Android.
                </p>
              )}
              <p className="mt-6 text-sm text-muted">
                Already learning on another device?{' '}
                <button type="button" className="font-semibold text-brand-ink hover:underline" onClick={imports.choose}>
                  Import your progress
                </button>
              </p>
              {imports.dialog}
            </div>
          )}

          {step === 1 && (
            <div className="mx-auto max-w-md">
              <input
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value.slice(0, 32))}
                onKeyDown={(e) => e.key === 'Enter' && canNext && next()}
                placeholder="Your name or nickname"
                className="w-full rounded-2xl border border-line bg-surface px-5 py-4 text-center text-xl font-semibold text-ink outline-none placeholder:text-faint focus:border-brand"
              />
              <div className="mt-6 text-center text-sm font-semibold text-muted">Pick an avatar</div>
              <div className="mt-3">
                <AvatarPicker value={avatar} onChange={setAvatar} />
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="grid gap-3 sm:grid-cols-2">
              {EXPERIENCE.map((e) => (
                <button
                  key={e.value}
                  type="button"
                  onClick={() => setExperience(e.value)}
                  aria-pressed={experience === e.value}
                  className={cn('card relative flex items-start gap-4 p-5 text-left transition-all', experience === e.value ? 'border-brand bg-brand/10 ring-2 ring-brand/40' : 'hover:-translate-y-0.5')}
                >
                  {experience === e.value && <CircleCheck className="absolute top-3 right-3 h-5 w-5 text-brand-ink" aria-hidden />}
                  <span className="text-3xl">{e.emoji}</span>
                  <span>
                    <span className="block font-bold text-ink">{e.title}</span>
                    <span className="block text-sm text-muted">{e.body}</span>
                  </span>
                </button>
              ))}
            </div>
          )}

          {step === 3 && (
            <div className="grid gap-3">
              {ROLES.map((r) => {
                const info = ROLE_FOCUS[r.value];
                return (
                  <button
                    key={r.value}
                    type="button"
                    onClick={() => setRole(r.value)}
                    aria-pressed={role === r.value}
                    className={cn('card relative flex items-center gap-4 p-4 pr-10 text-left transition-all', role === r.value ? 'border-brand bg-brand/10 ring-2 ring-brand/40' : 'hover:-translate-y-0.5')}
                  >
                    {role === r.value && <CircleCheck className="absolute top-1/2 right-3 h-5 w-5 -translate-y-1/2 text-brand-ink" aria-hidden />}
                    <span className="text-3xl">{r.emoji}</span>
                    <span className="min-w-0">
                      <span className="block font-bold text-ink">{info.label}</span>
                      <span className="block text-sm text-muted">{info.blurb}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          {step === 4 && (
            <div>
              <div className="grid gap-3 sm:grid-cols-4">
                {GOALS.map((g) => (
                  <button
                    key={g.xp}
                    type="button"
                    onClick={() => setDailyGoal(g.xp)}
                    aria-pressed={dailyGoal === g.xp}
                    className={cn('card relative p-5 text-center transition-all', dailyGoal === g.xp ? 'border-brand bg-brand/10 ring-2 ring-brand/40' : 'hover:-translate-y-0.5')}
                  >
                    {dailyGoal === g.xp && <CircleCheck className="absolute top-3 right-3 h-5 w-5 text-brand-ink" aria-hidden />}
                    <div className="font-display text-3xl font-bold text-gradient">{g.xp}</div>
                    <div className="text-xs font-semibold text-faint">XP / day</div>
                    <div className="mt-2 font-bold text-ink">{g.label}</div>
                    <div className="text-xs text-muted">{g.body}</div>
                  </button>
                ))}
              </div>
              <div className="card mt-6 flex items-center gap-4 p-5">
                <Rocket className="h-8 w-8 shrink-0 text-brand-ink" />
                <div className="text-sm text-ink-soft">
                  Your launch point: <b className="text-ink">{startTrack.title}</b> ({startTrack.level}). Focus modules for {ROLE_FOCUS[role].label}:{' '}
                  {ROLE_FOCUS[role].modules
                    .slice(0, 3)
                    .map((m) => moduleById[m]?.title)
                    .filter(Boolean)
                    .join(', ')}
                  . You can explore anything, any time.
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="mt-10 flex items-center justify-between">
          {isWebVersion && step === 0 ? (
            <Button variant="ghost" onClick={skip}>
              Skip the questions
            </Button>
          ) : (
            <Button variant="ghost" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>
              <ArrowLeft className="h-4 w-4" /> Back
            </Button>
          )}
          <Button variant="primary" size="lg" onClick={next} disabled={!canNext}>
            {step === 0 ? 'Let’s go' : step === steps - 1 ? 'Start my journey' : 'Continue'} <ArrowRight className="h-5 w-5" />
          </Button>
        </div>
      </div>
    </div>
  );
}
