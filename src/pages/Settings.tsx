import { useState } from 'react';
import { Download, FolderOpen, Monitor, Moon, RefreshCw, Sun, Trash2, Undo2, Upload } from 'lucide-react';
import { AvatarPicker } from '@/components/AvatarPicker';
import { BrowserVersion } from '@/components/BrowserVersion';
import { dateTime, useProgressImport } from '@/components/ImportProgress';
import { OfflineUse } from '@/components/Offline';
import { ReminderSettings } from '@/components/Reminders';
import { Button, Card, Modal, PageHeader, Segmented, SectionTitle, Toggle } from '@/components/ui';
import { ROLE_FOCUS } from '@/content/curriculum';
import { exportBackup, resetEverything, undoableImport, undoImport } from '@/lib/backup';
import { appInfo, checkForUpdates, isElectron, isMobileApp, openExternal, REPO_URL, savedWhere, showDataFolder } from '@/lib/platform';
import { shareTextFile } from '@/lib/native';
import { isWebVersion } from '@/lib/web';
import { useProgress, type Experience, type Role } from '@/store/progress';
import { useUI } from '@/store/ui';


export function Settings() {
  const settings = useProgress((s) => s.settings);
  const profile = useProgress((s) => s.profile);
  const setSettings = useProgress((s) => s.setSettings);
  const updateProfile = useProgress((s) => s.updateProfile);
  const pushToast = useUI((s) => s.pushToast);
  const update = useUI((s) => s.update);
  const [confirm, setConfirm] = useState<'reset' | 'undo' | null>(null);
  const [checking, setChecking] = useState(false);
  const [importedAt, setImportedAt] = useState(undoableImport);
  const imports = useProgressImport(() => setImportedAt(undoableImport()));

  const doExport = async () => {
    const fileName = `aimlify-progress-${new Date().toISOString().slice(0, 10)}.json`;
    if (isMobileApp) {
      // Phones block download links: hand the file to the system share sheet instead.
      const ok = await shareTextFile(fileName, exportBackup(), 'AIMLify progress backup');
      if (!ok) pushToast({ kind: 'error', title: 'Export failed', body: 'The backup could not be shared.' });
      return;
    }
    const blob = new Blob([exportBackup()], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    pushToast({ kind: 'info', title: 'Progress exported', body: 'Keep the file somewhere safe.' });
  };

  const doCheck = async () => {
    setChecking(true);
    const status = await checkForUpdates();
    setChecking(false);
    useUI.getState().setUpdate(status);
    if (status.state === 'none') pushToast({ kind: 'info', title: 'You’re up to date', body: `AIMLify ${appInfo.version} is the latest version.` });
    else if (status.state === 'error') pushToast({ kind: 'error', title: 'Could not check for updates', body: status.message });
    else if (status.state === 'dev') pushToast({ kind: 'info', title: 'Development build', body: 'Update checks run in packaged builds.' });
  };

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader eyebrow="Settings" title="Make it yours" />
      <div className="space-y-6">
        <Card className="p-6">
          <SectionTitle>Profile</SectionTitle>
          <div className="space-y-5">
            <label className="block">
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Name</span>
              <input value={profile.name} onChange={(e) => updateProfile({ name: e.target.value.slice(0, 32) })} className="w-full rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 text-ink outline-none focus:border-brand" />
            </label>
            <div>
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Avatar</span>
              <AvatarPicker value={profile.avatar} onChange={(avatar) => updateProfile({ avatar })} />
            </div>
            <div>
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Experience</span>
              <Segmented
                size="sm"
                value={profile.experience}
                onChange={(v: Experience) => updateProfile({ experience: v })}
                options={[
                  { value: 'new', label: 'New to coding' },
                  { value: 'some', label: 'Some coding' },
                  { value: 'strong', label: 'Software engineer' },
                  { value: 'pro', label: 'Already in ML' },
                ]}
              />
            </div>
            <div>
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Target role</span>
              <Segmented size="sm" value={profile.role} onChange={(v: Role) => updateProfile({ role: v })} options={(Object.keys(ROLE_FOCUS) as Role[]).map((r) => ({ value: r, label: ROLE_FOCUS[r].label }))} />
            </div>
            <div>
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Daily XP goal</span>
              <Segmented value={profile.dailyGoal} onChange={(v) => updateProfile({ dailyGoal: v })} options={[30, 60, 100, 160].map((x) => ({ value: x, label: `${x} XP` }))} />
            </div>
          </div>
        </Card>

        <Card className="p-6">
          <SectionTitle>Appearance & feel</SectionTitle>
          <div className="space-y-5">
            <div>
              <span className="mb-1.5 block text-sm font-semibold text-ink-soft">Theme</span>
              <Segmented
                value={settings.theme}
                onChange={(v) => setSettings({ theme: v })}
                options={[
                  { value: 'dark', label: <span className="inline-flex items-center gap-1.5"><Moon className="h-4 w-4" /> Dark</span> },
                  { value: 'light', label: <span className="inline-flex items-center gap-1.5"><Sun className="h-4 w-4" /> Light</span> },
                  { value: 'system', label: <span className="inline-flex items-center gap-1.5"><Monitor className="h-4 w-4" /> System</span> },
                ]}
              />
            </div>
            <Toggle checked={settings.sound} onChange={(v) => setSettings({ sound: v })} label="Sound effects" description="Little chimes for correct answers and level-ups." />
            <Toggle checked={settings.confetti} onChange={(v) => setSettings({ confetti: v })} label="Confetti" description="Celebrate completions with a burst of confetti." />
            <Toggle checked={settings.reduceMotion} onChange={(v) => setSettings({ reduceMotion: v })} label="Reduce motion" description="Minimise animations throughout the app." />
          </div>
        </Card>

        {isMobileApp && <ReminderSettings />}
        {isWebVersion && <BrowserVersion />}
        <OfflineUse />

        <Card className="p-6">
          <SectionTitle>Your data</SectionTitle>
          <p className="mb-4 text-sm text-muted">Your progress is saved {savedWhere} — no account, no tracking. To carry on {isWebVersion ? 'in another browser or on another device' : 'on another device'}, export it here and import the file there: what you’ve done in both places is combined.</p>
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => void doExport()}>
              <Download className="h-4 w-4" /> Export progress
            </Button>
            <Button variant="secondary" onClick={imports.choose}>
              <Upload className="h-4 w-4" /> Import progress
            </Button>
            {isElectron && (
              <Button variant="ghost" onClick={showDataFolder}>
                <FolderOpen className="h-4 w-4" /> Open data folder
              </Button>
            )}
            <Button variant="ghost" className="text-bad-ink" onClick={() => setConfirm('reset')}>
              <Trash2 className="h-4 w-4" /> Reset everything
            </Button>
          </div>
          {importedAt && (
            <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted">
              Last import: {dateTime(importedAt)}
              <Button variant="ghost" size="sm" onClick={() => setConfirm('undo')}>
                <Undo2 className="h-4 w-4" /> Undo it
              </Button>
            </div>
          )}
          {imports.dialog}
        </Card>

        <Card className="p-6">
          <SectionTitle>About</SectionTitle>
          <div className="space-y-1 text-sm text-muted">
            <div>
              AIMLify <b className="text-ink">v{appInfo.version}</b>
              {appInfo.electron && ` · Electron ${appInfo.electron}`} · {isWebVersion ? 'browser version' : `${appInfo.platform} ${appInfo.arch}`}
            </div>
            {update?.state === 'available' && <div className="text-brand-ink">Version {update.version} is available.</div>}
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => void doCheck()} disabled={checking}>
              <RefreshCw className={`h-4 w-4 ${checking ? 'animate-spin' : ''}`} /> Check for updates
            </Button>
            <Button variant="ghost" onClick={() => openExternal(REPO_URL)}>
              View on GitHub
            </Button>
            <Button variant="ghost" onClick={() => openExternal(`${REPO_URL}/issues/new/choose`)}>
              Report a problem or suggest something
            </Button>
          </div>
        </Card>
      </div>

      <Modal open={confirm === 'reset'} onClose={() => setConfirm(null)} labelledBy="reset-title">
        <div id="reset-title" className="font-display text-xl font-bold text-ink">
          Reset all progress?
        </div>
        <p className="mt-2 text-sm text-muted">This permanently deletes your XP, lessons, achievements, notes, code and settings {savedWhere}. Consider exporting a backup first.</p>
        <div className="mt-6 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirm(null)}>
            Cancel
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              setConfirm(null);
              resetEverything();
            }}
          >
            Yes, reset everything
          </Button>
        </div>
      </Modal>

      <Modal open={confirm === 'undo'} onClose={() => setConfirm(null)} labelledBy="undo-title">
        <div id="undo-title" className="font-display text-xl font-bold text-ink">
          Undo the import?
        </div>
        <p className="mt-2 text-sm text-muted">
          Your progress goes back to how it was just before the import{importedAt ? ` on ${dateTime(importedAt)}` : ''}. Anything you’ve done since then goes too.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirm(null)}>
            Cancel
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              const undone = undoImport();
              setConfirm(null);
              setImportedAt(undoableImport());
              pushToast(undone ? { kind: 'info', title: 'Import undone', body: 'Your progress is back as it was before.' } : { kind: 'error', title: 'The import can’t be undone any more' });
            }}
          >
            Undo the import
          </Button>
        </div>
      </Modal>
    </div>
  );
}
