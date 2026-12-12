import { shareTextFile } from './native';
import { isMobileApp } from './platform';

/**
 * Save text as a file the learner keeps: the system share sheet on phones (download links don't work in
 * the mobile apps), an ordinary download on the desktop. Returns false if it could not be handed over.
 */
export async function saveTextFile(fileName: string, contents: string, title: string, mime = 'text/plain'): Promise<boolean> {
  if (isMobileApp) return shareTextFile(fileName, contents, title);
  const blob = new Blob([contents], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}
