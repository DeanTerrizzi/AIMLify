import { useId } from 'react';
import { cn } from '@/lib/util';

export type MascotMood = 'happy' | 'wow' | 'think' | 'cheer' | 'sleepy';

/**
 * Aimi — the AIMLify mascot: a cheerful ringed planet.
 */
export function Mascot({ size = 96, mood = 'happy', className, float = true }: { size?: number; mood?: MascotMood; className?: string; float?: boolean }) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const planet = `am-planet-${uid}`;
  const ring = `am-ring-${uid}`;
  const shine = `am-shine-${uid}`;
  const ink = '#1e1b4b';

  const eyes = () => {
    switch (mood) {
      case 'cheer':
        return (
          <>
            <path d="M43 56 q6 -7 12 0" stroke={ink} strokeWidth="3.4" fill="none" strokeLinecap="round" />
            <path d="M65 56 q6 -7 12 0" stroke={ink} strokeWidth="3.4" fill="none" strokeLinecap="round" />
          </>
        );
      case 'sleepy':
        return (
          <>
            <path d="M43 57 q6 4 12 0" stroke={ink} strokeWidth="3.2" fill="none" strokeLinecap="round" />
            <path d="M65 57 q6 4 12 0" stroke={ink} strokeWidth="3.2" fill="none" strokeLinecap="round" />
          </>
        );
      default:
        return (
          <>
            <ellipse cx="49" cy="56" rx="6" ry={mood === 'wow' ? 7.5 : 6.6} fill="#fff" />
            <ellipse cx="71" cy="56" rx="6" ry={mood === 'wow' ? 7.5 : 6.6} fill="#fff" />
            <circle cx={mood === 'think' ? 51.5 : 50} cy={mood === 'think' ? 54 : 57.2} r="3.4" fill={ink} />
            <circle cx={mood === 'think' ? 73.5 : 72} cy={mood === 'think' ? 54 : 57.2} r="3.4" fill={ink} />
            <circle cx={mood === 'think' ? 52.5 : 51.2} cy={mood === 'think' ? 52.8 : 55.8} r="1.2" fill="#fff" />
            <circle cx={mood === 'think' ? 74.5 : 73.2} cy={mood === 'think' ? 52.8 : 55.8} r="1.2" fill="#fff" />
          </>
        );
    }
  };

  const mouth = () => {
    switch (mood) {
      case 'wow':
        return <ellipse cx="60" cy="69" rx="4.2" ry="5" fill={ink} />;
      case 'think':
        return <path d="M54 70 q6 -3 12 1" stroke={ink} strokeWidth="3" fill="none" strokeLinecap="round" />;
      case 'cheer':
        return <path d="M51 65 q9 12 18 0 z" fill={ink} />;
      case 'sleepy':
        return <path d="M56 69 q4 2 8 0" stroke={ink} strokeWidth="2.6" fill="none" strokeLinecap="round" />;
      default:
        return <path d="M52 66 q8 8 16 0" stroke={ink} strokeWidth="3.2" fill="none" strokeLinecap="round" />;
    }
  };

  return (
    <svg width={size} height={size} viewBox="0 0 120 120" className={cn(float && 'animate-float', 'drop-shadow-[0_10px_18px_rgba(139,92,246,0.35)]', className)} aria-hidden="true">
      <defs>
        <linearGradient id={planet} x1="0.15" y1="0.1" x2="0.85" y2="0.95">
          <stop offset="0" stopColor="#c4b5fd" />
          <stop offset="0.45" stopColor="#a78bfa" />
          <stop offset="1" stopColor="#d946ef" />
        </linearGradient>
        <linearGradient id={ring} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#fbbf24" />
          <stop offset="1" stopColor="#fb923c" />
        </linearGradient>
        <radialGradient id={shine} cx="0.35" cy="0.3" r="0.6">
          <stop offset="0" stopColor="#fff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </radialGradient>
      </defs>
      {/* back half of the ring */}
      <g transform="rotate(-16 60 78)">
        <path d="M10 78 A50 13 0 0 1 110 78" stroke={`url(#${ring})`} strokeWidth="6.5" fill="none" strokeLinecap="round" opacity="0.85" />
      </g>
      <circle cx="60" cy="60" r="34" fill={`url(#${planet})`} />
      <circle cx="60" cy="60" r="34" fill={`url(#${shine})`} />
      {/* craters */}
      <circle cx="80" cy="44" r="3.2" fill="#7c3aed" opacity="0.25" />
      <circle cx="40" cy="76" r="2.4" fill="#7c3aed" opacity="0.22" />
      {eyes()}
      {mouth()}
      <circle cx="41" cy="65" r="3.6" fill="#fb7185" opacity="0.55" />
      <circle cx="79" cy="65" r="3.6" fill="#fb7185" opacity="0.55" />
      {/* front half of the ring */}
      <g transform="rotate(-16 60 78)">
        <path d="M10 78 A50 13 0 0 0 110 78" stroke={`url(#${ring})`} strokeWidth="6.5" fill="none" strokeLinecap="round" />
      </g>
      {mood === 'cheer' && (
        <g fill="#fde047">
          <path d="M16 22 l2 5 5 2 -5 2 -2 5 -2 -5 -5 -2 5 -2z" />
          <path d="M100 16 l1.5 3.5 3.5 1.5 -3.5 1.5 -1.5 3.5 -1.5 -3.5 -3.5 -1.5 3.5 -1.5z" />
          <path d="M104 96 l1.5 3.5 3.5 1.5 -3.5 1.5 -1.5 3.5 -1.5 -3.5 -3.5 -1.5 3.5 -1.5z" />
        </g>
      )}
      {mood === 'sleepy' && (
        <text x="88" y="30" fontSize="14" fontWeight="700" fill="#a78bfa" fontFamily="sans-serif">
          z
        </text>
      )}
    </svg>
  );
}

export function SpeechBubble({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={cn('relative rounded-2xl border border-line bg-surface px-4 py-3 text-sm text-ink-soft shadow-sm', className)}>
      <span className="absolute top-1/2 -left-2 h-4 w-4 -translate-y-1/2 rotate-45 border-b border-l border-line bg-surface" />
      <div className="relative">{children}</div>
    </div>
  );
}
