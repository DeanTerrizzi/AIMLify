/** The code a learner has typed into exercises, kept on the device under one key per exercise. */
const PREFIX = 'am-code:';

export function loadDraft(id: string, starter: string): string {
  try {
    return localStorage.getItem(PREFIX + id) ?? starter;
  } catch {
    return starter;
  }
}

/** Unchanged starter code isn't kept: it would hide a corrected starter in a later release. */
export function saveDraft(id: string, code: string, starter: string): void {
  try {
    if (code === starter) localStorage.removeItem(PREFIX + id);
    else localStorage.setItem(PREFIX + id, code);
  } catch {
    /* storage full or blocked */
  }
}

export function allDrafts(): Record<string, string> {
  const drafts: Record<string, string> = {};
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key?.startsWith(PREFIX)) drafts[key.slice(PREFIX.length)] = localStorage.getItem(key) ?? '';
    }
  } catch {
    /* storage blocked */
  }
  return drafts;
}

export function replaceDrafts(drafts: Record<string, string>): void {
  try {
    for (const id of Object.keys(allDrafts())) localStorage.removeItem(PREFIX + id);
    for (const [id, code] of Object.entries(drafts)) localStorage.setItem(PREFIX + id, code);
  } catch {
    /* storage full or blocked */
  }
}
