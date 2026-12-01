/** Little bits of delight: synthesized sound effects and confetti. No audio files needed. */
import confetti from 'canvas-confetti';

let soundOn = true;
let motionOn = true;
let confettiOn = true;

export function configureFx(opts: { sound: boolean; motion: boolean; confetti: boolean }) {
  soundOn = opts.sound;
  motionOn = opts.motion;
  confettiOn = opts.confetti;
}

let ctx: AudioContext | null = null;
function audio(): AudioContext | null {
  if (!soundOn) return null;
  try {
    ctx ??= new AudioContext();
    if (ctx.state === 'suspended') void ctx.resume();
    return ctx;
  } catch {
    return null;
  }
}

function tone(freq: number, start: number, duration: number, type: OscillatorType = 'sine', gain = 0.08) {
  const ac = audio();
  if (!ac) return;
  const osc = ac.createOscillator();
  const g = ac.createGain();
  osc.type = type;
  osc.frequency.value = freq;
  const t0 = ac.currentTime + start;
  g.gain.setValueAtTime(0, t0);
  g.gain.linearRampToValueAtTime(gain, t0 + 0.012);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);
  osc.connect(g).connect(ac.destination);
  osc.start(t0);
  osc.stop(t0 + duration + 0.02);
}

export type Sound = 'correct' | 'wrong' | 'complete' | 'levelup' | 'click' | 'achievement' | 'tick';

export function playSound(sound: Sound) {
  if (!soundOn) return;
  switch (sound) {
    case 'correct':
      tone(660, 0, 0.12, 'triangle');
      tone(990, 0.08, 0.18, 'triangle');
      break;
    case 'wrong':
      tone(220, 0, 0.16, 'square', 0.04);
      tone(180, 0.1, 0.2, 'square', 0.035);
      break;
    case 'complete':
      [523, 659, 784, 1047].forEach((f, i) => tone(f, i * 0.09, 0.22, 'triangle'));
      break;
    case 'levelup':
      [392, 523, 659, 784, 1047, 1319].forEach((f, i) => tone(f, i * 0.08, 0.3, 'triangle', 0.07));
      break;
    case 'achievement':
      [784, 988, 1175].forEach((f, i) => tone(f, i * 0.1, 0.28, 'sine', 0.08));
      break;
    case 'click':
      tone(880, 0, 0.04, 'sine', 0.03);
      break;
    case 'tick':
      tone(1200, 0, 0.03, 'square', 0.015);
      break;
  }
}

const COLORS = ['#a78bfa', '#e879f9', '#fbbf24', '#34d399', '#38bdf8', '#fb7185'];

export function celebrate(intensity: 'small' | 'big' = 'small') {
  if (!confettiOn || !motionOn) return;
  if (intensity === 'small') {
    void confetti({ particleCount: 70, spread: 70, origin: { y: 0.7 }, colors: COLORS, scalar: 0.9, disableForReducedMotion: true });
    return;
  }
  const end = Date.now() + 900;
  const frame = () => {
    void confetti({ particleCount: 5, angle: 60, spread: 60, origin: { x: 0, y: 0.75 }, colors: COLORS, disableForReducedMotion: true });
    void confetti({ particleCount: 5, angle: 120, spread: 60, origin: { x: 1, y: 0.75 }, colors: COLORS, disableForReducedMotion: true });
    if (Date.now() < end) requestAnimationFrame(frame);
  };
  frame();
}
