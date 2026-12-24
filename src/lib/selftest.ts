/**
 * Self-test for the mobile smoke builds only (built with VITE_AIML_SELFTEST=1 in mobile.yml; release
 * builds never include it). Runs real Python (Pyodide + NumPy, which ship with the app) and a real scikit-learn
 * model (downloaded on first use) inside the app, and logs the outcome for the emulator scripts to check.
 */
import { nativePlatform } from './native';
import { python } from './python';

const SKLEARN_CHECK = `import numpy as np
from sklearn.linear_model import LogisticRegression
X = np.array([[0.0], [1.0], [2.0], [3.0]])
y = np.array([0, 0, 1, 1])
print(LogisticRegression().fit(X, y).predict([[0.2], [2.8]]).tolist())`;

export async function runSelfTest(): Promise<void> {
  try {
    const r = await python.run('import numpy as np\nprint(int(np.arange(10).sum()))', { timeoutMs: 90_000 });
    console.info(r.ok && r.output.includes('45') ? '[aimlify] python ok' : `[aimlify] python failed: ${r.phase} ${r.error ?? r.output}`);
  } catch (e) {
    console.info(`[aimlify] python failed: ${String(e)}`);
  }
  await checkSklearn();
  await checkOnboardingSelection();
  await checkLabNeedsInteraction();
  await checkReminders();
  await openCodeEditor();
}

/** The Android script starts the app without a connection, so the download may take a few tries. */
async function checkSklearn(): Promise<void> {
  let problem = '';
  for (let i = 0; i < 30; i++) {
    try {
      const r = await python.run(SKLEARN_CHECK, { timeoutMs: 240_000 });
      if (r.ok && r.output.includes('[0, 1]')) {
        console.info('[aimlify] sklearn ok');
        return;
      }
      problem = `${r.phase} ${r.error ?? r.output}`;
    } catch (e) {
      problem = String(e);
    }
    await pause(4000);
  }
  console.info(`[aimlify] sklearn failed: ${problem}`);
}

const pause = (ms: number) => new Promise((r) => setTimeout(r, ms));
const buttonWith = (re: RegExp) => [...document.querySelectorAll('button')].find((b) => re.test(b.textContent ?? ''));

/**
 * On a fresh install, step through onboarding and check that a chosen option looks different from the
 * others (a stylesheet bug once made selections invisible on every platform).
 */
async function checkOnboardingSelection(): Promise<void> {
  const { useProgress } = await import('@/store/progress');
  if (useProgress.getState().profile.onboarded) return;
  try {
    buttonWith(/Let.s go/)?.click();
    await pause(500);
    const input = document.querySelector('input');
    if (input) {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, 'Test');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    await pause(300);
    buttonWith(/Continue/)?.click();
    await pause(600);
    const options = [...document.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')];
    options[2]?.click();
    await pause(500);
    const look = (b: HTMLElement | undefined) => (b ? `${getComputedStyle(b).borderTopColor}|${getComputedStyle(b).boxShadow}` : '');
    const visible = options.length >= 3 && options[2].getAttribute('aria-pressed') === 'true' && look(options[2]) !== look(options[0]);
    console.info(visible ? '[aimlify] onboarding selection visible' : `[aimlify] onboarding selection invisible (${options.length} options)`);
  } catch (e) {
    console.info(`[aimlify] onboarding selection invisible: ${String(e)}`);
  }
}

/** Opening a lesson with a lab inside must not award the lab's XP until the learner uses the lab. */
async function checkLabNeedsInteraction(): Promise<void> {
  const { useProgress } = await import('@/store/progress');
  if (!useProgress.getState().profile.onboarded) {
    useProgress.getState().completeOnboarding({ name: 'Test', avatar: '🧑‍🚀', experience: 'some', role: 'ml-engineer', dailyGoal: 50 });
  }
  const before = useProgress.getState().xp;
  window.location.hash = '#/lesson/gradient-descent';
  await pause(4000);
  const s = useProgress.getState();
  console.info(!s.labs['gradient-descent'] && s.xp === before ? '[aimlify] lab xp ok' : '[aimlify] lab xp awarded without interaction');
}

/**
 * With permission (the Android script grants it), the phone must accept a two-week plan of reminders and show one.
 * Without it (iOS), only check that the phone answers: turning reminders on would open a question nobody answers.
 */
async function checkReminders(): Promise<void> {
  try {
    const { LocalNotifications } = await import('@capacitor/local-notifications');
    const { display } = await LocalNotifications.checkPermissions();
    if (nativePlatform === 'ios' && display !== 'granted') {
      console.info(`[aimlify] reminders ok (permission: ${display})`);
      return;
    }
    const [{ planReminders, turnOnReminders }, { useProgress }] = await Promise.all([import('./reminders'), import('@/store/progress')]);
    const on = await turnOnReminders();
    const planned = (await LocalNotifications.getPending()).notifications.length;
    const [{ title, body }] = planReminders(useProgress.getState());
    await LocalNotifications.schedule({
      notifications: [{ id: 99, title, body, largeBody: body, channelId: 'study-reminders', isExactNotification: false, schedule: { at: new Date(Date.now() + 3000), allowWhileIdle: true } }],
    });
    let shown = false;
    for (let i = 0; i < 30 && !shown; i++) {
      await pause(1000);
      shown = (await LocalNotifications.getDeliveredNotifications()).notifications.some((n) => n.id === 99);
    }
    console.info(on && planned >= 5 && shown ? '[aimlify] reminders ok' : `[aimlify] reminders failed: on ${on}, ${planned} planned, shown ${shown}`);
    // Time for the Android script to take a picture of it.
    await pause(8000);
  } catch (e) {
    console.info(`[aimlify] reminders failed: ${String(e)}`);
  }
}

/**
 * Opens the Python sandbox with its editor centred on screen, so the Android script can tap the middle
 * of the screen to bring up the real on-screen keyboard, then says where the row of code keys is.
 */
async function openCodeEditor(): Promise<void> {
  window.location.hash = '#/labs/python-sandbox';
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 500));
    const editor = document.querySelector('.cm-editor');
    if (!editor) continue;
    editor.scrollIntoView({ block: 'center' });
    await new Promise((r) => setTimeout(r, 800));
    const r = editor.getBoundingClientRect();
    console.info(`[aimlify] editor ready ${Math.round(r.top)}-${Math.round(r.bottom)} of ${window.innerHeight}`);
    watchCodeKeys();
    return;
  }
  console.info('[aimlify] editor not found');
}

/**
 * Says when the row of code keys can be seen above the keyboard, and when it no longer can. The page itself must have
 * made room for the keyboard: otherwise the row is there, but behind the keyboard.
 */
function watchCodeKeys(): void {
  const full = window.innerHeight;
  let lastPlace = '';
  let lastSeen = false;
  setInterval(() => {
    const row = document.querySelector('[data-code-keybar]')?.getBoundingClientRect();
    const top = Math.round(window.visualViewport?.offsetTop ?? 0);
    const bottom = top + Math.round(window.visualViewport?.height ?? window.innerHeight);
    const place = `${row ? `${Math.round(row.top)}-${Math.round(row.bottom)}` : 'absent'}, in view ${top}-${bottom}, page ${window.innerHeight} of ${full}`;
    if (place !== lastPlace) console.info(`[aimlify] code keys ${place}`);
    lastPlace = place;
    const uncovered = !!row && !!document.elementFromPoint(row.left + row.width / 2, row.top + row.height / 2)?.closest('[data-code-keybar]');
    const seen = uncovered && bottom - top < full - 150 && row.top >= top - 1 && row.bottom <= bottom + 1;
    if (seen !== lastSeen) console.info(seen ? '[aimlify] code keys above the keyboard' : '[aimlify] code keys no longer above a keyboard');
    lastSeen = seen;
  }, 250);
}
