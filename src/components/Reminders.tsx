import { useEffect, useId, useState } from 'react';
import { Bell } from 'lucide-react';
import { nativePlatform } from '@/lib/native';
import { isMobileApp } from '@/lib/platform';
import { remindersAllowed, turnOnReminders } from '@/lib/reminders';
import { liveStreak, useProgress } from '@/store/progress';
import { useUI } from '@/store/ui';
import { Button, Card, SectionTitle, Toggle } from './ui';

const OFF_IN_PHONE = 'Notifications are turned off for AIMLify in this device’s settings. Turn them on there first.';

/** "19:00" the way this device writes times. */
function clock(time: string): string {
  const [h, m] = time.split(':').map(Number);
  return new Date(2026, 0, 1, h, m).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}

/** Phone apps: the reminders card in Settings. */
export function ReminderSettings() {
  const { reminders, reminderTime } = useProgress((s) => s.settings);
  const setSettings = useProgress((s) => s.setSettings);
  const [blocked, setBlocked] = useState(false);
  const timeId = useId();

  // Permission can be taken away in the phone's own settings, and given back there.
  useEffect(() => {
    if (!reminders) return;
    const check = () => void remindersAllowed().then((ok) => setBlocked(!ok));
    check();
    document.addEventListener('visibilitychange', check);
    return () => document.removeEventListener('visibilitychange', check);
  }, [reminders]);

  const toggle = async (on: boolean) => {
    if (on) setBlocked(!(await turnOnReminders()));
    else {
      setBlocked(false);
      setSettings({ reminders: false, reminderAsked: true });
    }
  };

  return (
    <Card className="p-6">
      <SectionTitle>Reminders</SectionTitle>
      <Toggle checked={reminders} onChange={(v) => void toggle(v)} label="Study reminders" description="A notification on days you haven’t studied yet, with your streak and the flashcards that are due." />
      {blocked && <p className="mt-4 rounded-xl border border-warn/40 bg-warn/10 px-3.5 py-2.5 text-sm text-ink-soft">{OFF_IN_PHONE}</p>}
      {reminders && (
        <>
          <div className="mt-5 flex items-center justify-between gap-4">
            <label htmlFor={timeId} className="font-semibold text-ink">
              Remind me at
            </label>
            <input
              id={timeId}
              type="time"
              value={reminderTime}
              onChange={(e) => e.target.value && setSettings({ reminderTime: e.target.value.slice(0, 5) })}
              className="rounded-xl border border-line bg-surface-2 px-3.5 py-2 text-ink outline-none focus:border-brand"
            />
          </div>
          <p className="mt-3 text-sm text-muted">{nativePlatform === 'android' && 'Android may show them up to an hour later. '}They come from this device, not from a server. If you don’t open the app, they get rarer and stop after two weeks.</p>
        </>
      )}
    </Card>
  );
}

/** Phone apps: offers reminders once, on Home, when there's a streak worth keeping. */
export function ReminderOffer() {
  const { reminders, reminderAsked, reminderTime } = useProgress((s) => s.settings);
  const setSettings = useProgress((s) => s.setSettings);
  const streak = useProgress((s) => liveStreak(s.streak));
  const pushToast = useUI((s) => s.pushToast);
  if (!isMobileApp || reminders || reminderAsked || streak < 2) return null;

  const turnOn = async () => {
    const on = await turnOnReminders();
    pushToast({ kind: 'info', title: on ? `Reminders are on for ${clock(reminderTime)}` : 'Reminders are still off', body: on ? 'You can change the time in Settings.' : OFF_IN_PHONE });
  };

  return (
    <Card className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center">
      <div className="flex flex-1 items-start gap-3">
        <Bell className="mt-0.5 h-5 w-5 shrink-0 text-brand-ink" />
        <div className="text-sm text-muted">
          <span className="font-semibold text-ink">You’re on a {streak}-day streak.</span> Want a reminder on days you haven’t studied yet?
        </div>
      </div>
      <div className="flex justify-end gap-2">
        <Button variant="ghost" size="sm" onClick={() => setSettings({ reminderAsked: true })}>
          No, thanks
        </Button>
        <Button variant="primary" size="sm" onClick={() => void turnOn()}>
          Remind me
        </Button>
      </div>
    </Card>
  );
}
