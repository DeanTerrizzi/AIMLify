import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron';

const info = ipcRenderer.sendSync('app:info');

function subscribe<T>(channel: string, cb: (payload: T) => void) {
  const handler = (_event: IpcRendererEvent, payload: T) => cb(payload);
  ipcRenderer.on(channel, handler);
  return () => {
    ipcRenderer.removeListener(channel, handler);
  };
}

contextBridge.exposeInMainWorld('aiml', {
  info,
  storage: {
    getItem: (key: string): string | null => ipcRenderer.sendSync('store:get', key),
    setItem: (key: string, value: string): Promise<boolean> => ipcRenderer.invoke('store:set', key, value),
    setItemSync: (key: string, value: string): boolean => ipcRenderer.sendSync('store:setSync', key, value),
    removeItem: (key: string): Promise<boolean> => ipcRenderer.invoke('store:remove', key),
  },
  openExternal: (url: string) => ipcRenderer.invoke('shell:openExternal', url),
  showDataFolder: () => ipcRenderer.invoke('shell:showData'),
  exportProject: (folderName: string, files: Record<string, string>) => ipcRenderer.invoke('project:export', folderName, files),
  checkForUpdates: () => ipcRenderer.invoke('update:check'),
  installUpdate: () => ipcRenderer.invoke('update:install'),
  onUpdateStatus: (cb: (status: unknown) => void) => subscribe('update:status', cb),
  onNavigate: (cb: (route: string) => void) => subscribe('app:navigate', cb),
  onCommand: (cb: (name: string) => void) => subscribe('app:command', cb),
});
