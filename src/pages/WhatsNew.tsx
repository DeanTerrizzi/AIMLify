import { Sparkles } from 'lucide-react';
import changelog from '@/content/changelog.md?raw';
import { Markdown } from '@/components/Markdown';
import { Card, PageHeader } from '@/components/ui';
import { appInfo } from '@/lib/platform';

export function WhatsNew() {
  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader eyebrow={`Version ${appInfo.version}`} title="What’s new" subtitle="AIMLify grows with every release — new lessons, labs, problems and features." icon={<Sparkles className="h-7 w-7" />} />
      <Card className="p-8">
        <Markdown>{changelog}</Markdown>
      </Card>
    </div>
  );
}
