import { create } from 'zustand';
import type { ReleaseHighlights } from '@/content/releases';
import type { UpdateStatus } from '@/lib/platform';
import { celebrate, playSound } from '@/lib/fx';

export type ToastKind = 'xp' | 'achievement' | 'goal' | 'info' | 'error' | 'streak';

export interface Toast {
  id: number;
  kind: ToastKind;
  title: string;
  body?: string;
  icon?: string;
  amount?: number;
}

interface UIState {
  toasts: Toast[];
  levelUp: number | null;
  searchOpen: boolean;
  update: UpdateStatus | null;
  updateDismissed: boolean;
  /** The "what's new" card shown once after an update. */
  whatsNew: ReleaseHighlights | null;
  pushToast(t: Omit<Toast, 'id'>): void;
  dismissToast(id: number): void;
  showLevelUp(level: number): void;
  closeLevelUp(): void;
  setSearchOpen(open: boolean): void;
  setUpdate(status: UpdateStatus): void;
  dismissUpdate(): void;
  showWhatsNew(release: ReleaseHighlights | null): void;
}

let nextId = 1;
const timers = new Map<number, ReturnType<typeof setTimeout>>();

export const useUI = create<UIState>()((set, get) => ({
  whatsNew: null,
  toasts: [],
  levelUp: null,
  searchOpen: false,
  update: null,
  updateDismissed: false,

  pushToast(t) {
    const toasts = get().toasts;
    // Merge consecutive XP toasts into one running total.
    if (t.kind === 'xp') {
      const last = toasts.find((x) => x.kind === 'xp');
      if (last) {
        const merged: Toast = { ...last, amount: (last.amount ?? 0) + (t.amount ?? 0), title: `+${(last.amount ?? 0) + (t.amount ?? 0)} XP`, body: t.body };
        set({ toasts: toasts.map((x) => (x.id === last.id ? merged : x)) });
        scheduleDismiss(last.id, 2400);
        return;
      }
    }
    const id = nextId++;
    set({ toasts: [...toasts, { ...t, id }].slice(-5) });
    if (t.kind === 'achievement') {
      playSound('achievement');
      celebrate('small');
    }
    scheduleDismiss(id, t.kind === 'xp' ? 2400 : t.kind === 'error' ? 6000 : 4500);
  },
  dismissToast(id) {
    set({ toasts: get().toasts.filter((t) => t.id !== id) });
  },
  showLevelUp(level) {
    playSound('levelup');
    celebrate('big');
    set({ levelUp: level });
  },
  closeLevelUp() {
    set({ levelUp: null });
  },
  showWhatsNew(release) {
    set({ whatsNew: release });
  },
  setSearchOpen(open) {
    set({ searchOpen: open });
  },
  setUpdate(status) {
    set({ update: status, updateDismissed: status.state === 'available' ? false : get().updateDismissed });
  },
  dismissUpdate() {
    set({ updateDismissed: true });
  },
}));

function scheduleDismiss(id: number, ms: number) {
  clearTimeout(timers.get(id));
  timers.set(
    id,
    setTimeout(() => {
      useUI.getState().dismissToast(id);
      timers.delete(id);
    }, ms),
  );
}
