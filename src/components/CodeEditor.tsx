import CodeMirror from '@uiw/react-codemirror';
import { python as pythonLang } from '@codemirror/lang-python';
import { EditorView, keymap } from '@codemirror/view';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTheme } from '@/lib/theme';
import { CodeKeyBar } from './CodeKeyBar';

/** Touch screens get a row of code keys above the on-screen keyboard. */
const isTouch = typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)').matches === true;

const baseTheme = EditorView.theme({
  '&': { backgroundColor: 'var(--am-code-bg)' },
  '.cm-gutters': { backgroundColor: 'var(--am-code-bg)', borderRight: '1px solid var(--am-line)', color: 'var(--am-faint)' },
  '.cm-activeLine': { backgroundColor: 'color-mix(in oklab, var(--am-brand) 7%, transparent)' },
  '.cm-activeLineGutter': { backgroundColor: 'transparent', color: 'var(--am-ink)' },
  '.cm-content': { padding: '10px 0' },
});

export function CodeEditor({
  value,
  onChange,
  onRun,
  readOnly,
  language = 'python',
  minHeight = '160px',
  maxHeight = '460px',
}: {
  value: string;
  onChange?: (v: string) => void;
  onRun?: () => void;
  readOnly?: boolean;
  language?: 'python';
  minHeight?: string;
  maxHeight?: string;
}) {
  const theme = useTheme();
  // Keep the latest run handler in a ref so the editor's extensions stay stable while typing.
  const runRef = useRef(onRun);
  useEffect(() => {
    runRef.current = onRun;
  }, [onRun]);
  const [view, setView] = useState<EditorView | null>(null);
  const [focused, setFocused] = useState(false);
  const extensions = useMemo(
    () => [
      pythonLang(),
      baseTheme,
      EditorView.lineWrapping,
      // Keep the cursor clear of the code-key row when the editor scrolls it into view.
      ...(isTouch ? [EditorView.scrollMargins.of(() => ({ bottom: 64 }))] : []),
      keymap.of([
        {
          key: 'Mod-Enter',
          run: () => {
            runRef.current?.();
            return true;
          },
        },
      ]),
    ],
    [language],
  );
  return (
    <div className="overflow-hidden rounded-2xl border border-line" onFocus={() => setFocused(true)} onBlur={() => setFocused(false)}>
      <CodeMirror
        value={value}
        onChange={onChange}
        onCreateEditor={setView}
        extensions={extensions}
        theme={theme === 'dark' ? 'dark' : 'light'}
        readOnly={readOnly}
        editable={!readOnly}
        minHeight={minHeight}
        maxHeight={maxHeight}
        basicSetup={{ foldGutter: false, highlightActiveLineGutter: true, autocompletion: true, tabSize: 4 }}
      />
      {isTouch && focused && !readOnly && view && <CodeKeyBar view={view} language={language} />}
    </div>
  );
}
