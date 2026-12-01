import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { cursorCharLeft, cursorCharRight, indentMore, undo } from '@codemirror/commands';
import type { EditorView } from '@codemirror/view';

/**
 * A row of programming keys shown above the on-screen keyboard while a code editor has focus on a
 * touch device. Phone keyboards hide Tab, brackets and operators behind several taps.
 */
const KEYS = {
  python: ['⇥', '(', ')', ':', '=', '[', ']', '{', '}', '+', '-', '*', '/', '<', '>', '"', "'", '_', '#', ',', '.', '←', '→', '↶'],
} as const;

const LABELS: Record<string, string> = { '⇥': 'Indent', '←': 'Move left', '→': 'Move right', '↶': 'Undo' };

function press(view: EditorView, key: string) {
  switch (key) {
    case '⇥':
      if (view.state.selection.main.empty) view.dispatch(view.state.replaceSelection('    '));
      else indentMore(view);
      break;
    case '←':
      cursorCharLeft(view);
      break;
    case '→':
      cursorCharRight(view);
      break;
    case '↶':
      undo(view);
      break;
    default:
      view.dispatch(view.state.replaceSelection(key));
  }
  view.focus();
}

/** Distance from the bottom of the layout viewport to the top of the on-screen keyboard. */
function useKeyboardOffset(): number {
  const [offset, setOffset] = useState(0);
  useEffect(() => {
    const vv = window.visualViewport;
    if (!vv) return;
    // Android (Capacitor) shrinks the page above the keyboard; iOS shrinks only the visual viewport.
    const update = () => setOffset(Math.max(0, Math.round(window.innerHeight - vv.height - vv.offsetTop)));
    update();
    vv.addEventListener('resize', update);
    vv.addEventListener('scroll', update);
    return () => {
      vv.removeEventListener('resize', update);
      vv.removeEventListener('scroll', update);
    };
  }, []);
  return offset;
}

export function CodeKeyBar({ view, language }: { view: EditorView; language: 'python' }) {
  const offset = useKeyboardOffset();
  useEffect(() => {
    // Lets the Android emulator script confirm the row appeared (mobile smoke builds only).
    if (import.meta.env.VITE_AIML_SELFTEST === '1') console.info('[aimlify] code keys shown');
  }, []);
  return createPortal(
    <div
      className="fixed inset-x-0 z-[60] border-t border-line bg-elevated/95 px-2 pt-1.5 backdrop-blur-xl"
      // Above the keyboard no inset is needed; without one, clear the home indicator.
      style={{ bottom: offset, paddingBottom: offset > 0 ? 6 : 'calc(6px + var(--safe-area-inset-bottom, env(safe-area-inset-bottom)))' }}
      role="toolbar"
      aria-label="Code keys"
      data-code-keybar=""
    >
      <div className="flex gap-1.5 overflow-x-auto">
        {KEYS[language].map((key) => (
          <button
            key={key}
            type="button"
            // Keep focus (and the keyboard) in the editor.
            onPointerDown={(e) => e.preventDefault()}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => press(view, key)}
            aria-label={LABELS[key] ?? key}
            className="h-10 min-w-10 shrink-0 rounded-lg border border-line bg-surface px-2.5 font-mono text-base font-semibold text-ink active:bg-surface-2"
          >
            {key}
          </button>
        ))}
      </div>
    </div>,
    document.body,
  );
}
