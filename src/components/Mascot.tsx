import { useId } from 'react';
import { cn } from '@/lib/util';

export type MascotMood = 'happy' | 'wow' | 'think' | 'cheer' | 'sleepy';

const GLOW = '#67e8f9';

/**
 * Aimi, the AIMLify mascot: a friendly robot whose face is a little screen.
 * Matches the robot drawn in the app icon (assets/ and build/icon.svg).
 */
export function Mascot({ size = 96, mood = 'happy', className, float = true }: { size?: number; mood?: MascotMood; className?: string; float?: boolean }) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const head = `am-head-${uid}`;
  const screen = `am-screen-${uid}`;
  const bulb = `am-bulb-${uid}`;
  const shine = `am-shine-${uid}`;

  const eyes = () => {
    switch (mood) {
      case 'cheer':
        return (
          <>
            <path d="M42 60 q6 -8 12 0" stroke={GLOW} strokeWidth="3.4" fill="none" strokeLinecap="round" />
            <path d="M66 60 q6 -8 12 0" stroke={GLOW} strokeWidth="3.4" fill="none" strokeLinecap="round" />
          </>
        );
      case 'sleepy':
        return (
          <>
            <path d="M43 59 q5 4 10 0" stroke={GLOW} strokeWidth="3" fill="none" strokeLinecap="round" />
            <path d="M67 59 q5 4 10 0" stroke={GLOW} strokeWidth="3" fill="none" strokeLinecap="round" />
          </>
        );
      case 'think': {
        return (
          <>
            <ellipse cx="49" cy="56" rx="4.4" ry="5.2" fill={GLOW} />
            <ellipse cx="73" cy="56" rx="4.4" ry="5.2" fill={GLOW} />
            <circle cx="50.6" cy="54" r="1.5" fill="#fff" />
            <circle cx="74.6" cy="54" r="1.5" fill="#fff" />
          </>
        );
      }
      default: {
        const big = mood === 'wow';
        return (
          <>
            <ellipse cx="48" cy="58" rx={big ? 6 : 5} ry={big ? 7 : 6} fill={GLOW} />
            <ellipse cx="72" cy="58" rx={big ? 6 : 5} ry={big ? 7 : 6} fill={GLOW} />
            <circle cx="49.6" cy="56" r={big ? 2 : 1.6} fill="#fff" />
            <circle cx="73.6" cy="56" r={big ? 2 : 1.6} fill="#fff" />
          </>
        );
      }
    }
  };

  const mouth = () => {
    switch (mood) {
      case 'wow':
        return <ellipse cx="60" cy="71" rx="3.6" ry="4.2" stroke={GLOW} strokeWidth="2.6" fill="none" />;
      case 'think':
        return <path d="M54 71 q6 -3 12 1" stroke={GLOW} strokeWidth="2.8" fill="none" strokeLinecap="round" />;
      case 'cheer':
        return <path d="M50 66 q10 12 20 0 z" fill={GLOW} />;
      case 'sleepy':
        return <path d="M56 70 q4 2 8 0" stroke={GLOW} strokeWidth="2.4" fill="none" strokeLinecap="round" />;
      default:
        return <path d="M52 68 q8 7 16 0" stroke={GLOW} strokeWidth="3" fill="none" strokeLinecap="round" />;
    }
  };

  return (
    <svg width={size} height={size} viewBox="0 0 120 120" className={cn(float && 'animate-float', 'drop-shadow-[0_10px_18px_rgba(99,102,241,0.35)]', className)} aria-hidden="true">
      <defs>
        <linearGradient id={head} x1="0.1" y1="0.05" x2="0.9" y2="1">
          <stop offset="0" stopColor="#eef2ff" />
          <stop offset="0.5" stopColor="#a5b4fc" />
          <stop offset="1" stopColor="#22d3ee" />
        </linearGradient>
        <linearGradient id={screen} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1e1b4b" />
          <stop offset="1" stopColor="#0b1026" />
        </linearGradient>
        <radialGradient id={bulb} cx="0.4" cy="0.35" r="0.65">
          <stop offset="0" stopColor="#fff" />
          <stop offset="0.45" stopColor={GLOW} />
          <stop offset="1" stopColor="#06b6d4" />
        </radialGradient>
        <radialGradient id={shine} cx="0.3" cy="0.2" r="0.7">
          <stop offset="0" stopColor="#fff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </radialGradient>
      </defs>
      {/* antenna */}
      <line x1="60" y1="30" x2="60" y2="17" stroke="#a5b4fc" strokeWidth="3.2" strokeLinecap="round" />
      <circle cx="60" cy="13" r="6" fill={`url(#${bulb})`} />
      {/* ears */}
      <rect x="16" y="50" width="10" height="20" rx="4.5" fill="#818cf8" />
      <rect x="94" y="50" width="10" height="20" rx="4.5" fill="#22d3ee" />
      {/* body */}
      <rect x="42" y="88" width="36" height="20" rx="9" fill={`url(#${head})`} />
      <circle cx="60" cy="98" r="3.4" fill="#4f46e5" opacity="0.7" />
      {/* head and screen face */}
      <rect x="23" y="29" width="74" height="60" rx="21" fill={`url(#${head})`} />
      <rect x="23" y="29" width="74" height="60" rx="21" fill={`url(#${shine})`} />
      <rect x="32" y="41" width="56" height="38" rx="14" fill={`url(#${screen})`} />
      {eyes()}
      {mouth()}
      <circle cx="39.5" cy="69" r="3" fill="#f472b6" opacity="0.6" />
      <circle cx="80.5" cy="69" r="3" fill="#f472b6" opacity="0.6" />
      {mood === 'think' && (
        <g fill="#a5b4fc">
          <circle cx="98" cy="22" r="2.2" />
          <circle cx="105" cy="15" r="3" />
          <circle cx="113" cy="7" r="3.8" />
        </g>
      )}
      {mood === 'cheer' && (
        <g fill="#fde047">
          <path d="M14 22 l2 5 5 2 -5 2 -2 5 -2 -5 -5 -2 5 -2z" />
          <path d="M101 26 l1.5 3.5 3.5 1.5 -3.5 1.5 -1.5 3.5 -1.5 -3.5 -3.5 -1.5 3.5 -1.5z" />
          <path d="M106 92 l1.5 3.5 3.5 1.5 -3.5 1.5 -1.5 3.5 -1.5 -3.5 -3.5 -1.5 3.5 -1.5z" />
        </g>
      )}
      {mood === 'sleepy' && (
        <text x="92" y="30" fontSize="14" fontWeight="700" fill="#818cf8" fontFamily="sans-serif">
          z
        </text>
      )}
    </svg>
  );
}

/** A speech bubble whose tail points at the mascot: to its left (side by side) or above it (stacked). */
export function SpeechBubble({ children, className, tail = 'left' }: { children: React.ReactNode; className?: string; tail?: 'left' | 'top' }) {
  return (
    <div className={cn('relative rounded-2xl border border-line bg-surface px-4 py-3 text-sm text-ink-soft shadow-sm', className)}>
      <span
        className={cn(
          'absolute h-4 w-4 rotate-45 border-line bg-surface',
          tail === 'top' ? '-top-2 left-1/2 -translate-x-1/2 border-t border-l' : 'top-1/2 -left-2 -translate-y-1/2 border-b border-l',
        )}
      />
      <div className="relative">{children}</div>
    </div>
  );
}
