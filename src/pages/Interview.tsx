import { Link } from 'react-router-dom';
import { ArrowRight, Boxes, Briefcase, Building2, Mic, NotebookPen, Stethoscope, Swords, Timer } from 'lucide-react';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, SectionTitle } from '@/components/ui';
import { Icon } from '@/content/icons';
import { problems, trackById } from '@/content';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

const BANK = [
  { topic: 'coding', icon: 'Code', label: 'ML coding challenges' },
  { topic: 'system-design', icon: 'Network', label: 'ML system design' },
  { topic: 'llms', icon: 'MessagesSquare', label: 'Transformers & LLMs' },
  { topic: 'ml-fundamentals', icon: 'Brain', label: 'ML fundamentals' },
];

export function Interview() {
  const napkin = useProgress((s) => s.napkin);
  const doctor = useProgress((s) => s.doctor);
  const mock = useProgress((s) => s.mock);
  const drills = useProgress((s) => s.drills);
  const rounds = useProgress((s) => s.rounds);
  const loops = useProgress((s) => s.loops);
  const lessonsDone = useProgress((s) => s.lessons);
  const career = trackById['output-layer'];
  const interviewProblems = problems.filter((p) => BANK.some((b) => b.topic === p.topic)).length;

  const bestLoop = loops.history.reduce((m, h) => Math.max(m, h.score), 0);
  const games = [
    {
      to: '/interview/loop',
      title: 'Interview Loop',
      body: 'A full onsite for your role: coding, knowledge, design and behavioural rounds back to back against the clock, then a report.',
      icon: <Building2 className="h-7 w-7" />,
      color: 'from-violet-500 to-indigo-600',
      stat: loops.history.length ? `${loops.history.length} loops · best ${bestLoop}%` : 'Not attempted yet',
    },
    {
      to: '/interview/coding-round',
      title: 'Coding Round',
      body: 'A coding judge with a clock: algorithms, ML coding or AI-assisted rounds, hidden tests, no hints until time is up.',
      icon: <Timer className="h-7 w-7" />,
      color: 'from-cyan-400 to-blue-600',
      stat: rounds.history.length ? `${rounds.history.length} rounds · ${rounds.history.filter((r) => r.solved === r.total).length} cleared` : 'Not attempted yet',
    },
    {
      to: '/interview/napkin-math',
      title: 'Napkin Math Sprint',
      body: 'Estimate memory, FLOPs, training time, decode speed and cost on the spot, the way system-design and infrastructure interviews expect.',
      icon: <NotebookPen className="h-7 w-7" />,
      color: 'from-sky-400 to-indigo-500',
      stat: napkin.best.sprint !== undefined ? `Best 20-in-10: ${napkin.best.sprint}` : 'Not attempted yet',
    },
    {
      to: '/interview/training-doctor',
      title: 'Training Run Doctor',
      body: 'Diagnose eight broken training runs from their loss curves: exploding gradients, leakage, overfitting, unshuffled data and more.',
      icon: <Stethoscope className="h-7 w-7" />,
      color: 'from-amber-400 to-orange-500',
      stat: doctor.games ? `Best shift ${doctor.best}/8 · ${doctor.games} worked` : 'Not attempted yet',
    },
    {
      to: '/interview/mock',
      title: 'Mock Interview',
      body: 'Five problems against the clock in the style of your target role, then a full debrief with solutions.',
      icon: <Mic className="h-7 w-7" />,
      color: 'from-fuchsia-500 to-violet-600',
      stat: mock.sessions ? `${mock.sessions} sessions · best ${mock.best}/5` : 'Not attempted yet',
    },
    {
      to: '/interview/gauntlet',
      title: 'Metrics & Probability Gauntlet',
      body: 'Precision, recall, F1, AUC, Bayes and entropy at speed: three lives, a 30-second clock and a streak multiplier.',
      icon: <Swords className="h-7 w-7" />,
      color: 'from-rose-400 to-red-500',
      stat: drills.gauntlet.games ? `Best ${drills.gauntlet.best} · streak ${drills.gauntlet.bestStreak}` : 'Not attempted yet',
    },
    {
      to: '/interview/shapes',
      title: 'Tensor Shape Sprint',
      body: 'Read a few lines of PyTorch and give the output shape. Three minutes to build the instinct that prevents most ML bugs.',
      icon: <Boxes className="h-7 w-7" />,
      color: 'from-emerald-400 to-teal-500',
      stat: drills.shapes.games ? `Best ${drills.shapes.best} correct` : 'Not attempted yet',
    },
  ];

  return (
    <div>
      <PageHeader
        eyebrow="Output Layer"
        title="Interview prep"
        subtitle="AI and ML interviews test coding, ML fundamentals, system design, LLM know-how, quick estimates and how clearly you reason out loud. Train every muscle here."
        icon={<Briefcase className="h-7 w-7" />}
      />
      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {games.map((g) => (
          <Link key={g.to} to={g.to} className="card group overflow-hidden transition-all hover:-translate-y-1 hover:border-line-strong">
            <div className={cn('flex h-32 items-center justify-between bg-gradient-to-br p-6 text-white', g.color)}>
              <div className="grid h-14 w-14 place-items-center rounded-2xl bg-white/20 backdrop-blur">{g.icon}</div>
              <ArrowRight className="h-6 w-6 opacity-70 transition-transform group-hover:translate-x-1" />
            </div>
            <div className="p-5">
              <div className="font-display text-xl font-bold text-ink">{g.title}</div>
              <p className="mt-1 text-sm text-muted">{g.body}</p>
              <div className="mt-3">
                <Badge tone="brand">{g.stat}</Badge>
              </div>
            </div>
          </Link>
        ))}
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
        {career && (
          <Card className="p-6">
            <SectionTitle>Career guide</SectionTitle>
            <div className="space-y-5">
              {career.modules.map((m) => (
                <div key={m.id}>
                  <div className="mb-2 flex items-center gap-2 text-sm font-bold text-ink">
                    <Icon name={m.icon} className="h-4 w-4 text-amber-500" /> {m.title}
                  </div>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {m.lessons.map((l) => (
                      <Link key={l.id} to={`/lesson/${l.id}`} className={cn('flex items-center gap-2 rounded-xl border px-3 py-2 text-sm transition-colors', lessonsDone[l.id] ? 'border-emerald-400/35 text-ink' : 'border-line text-ink-soft hover:border-line-strong hover:text-ink')}>
                        <span className={cn('h-2 w-2 shrink-0 rounded-full', lessonsDone[l.id] ? 'bg-emerald-500' : 'bg-line-strong')} />
                        <span className="leading-snug">{l.title}</span>
                      </Link>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </Card>
        )}
        <div className="space-y-6">
          <Card className="p-6">
            <SectionTitle>Interview question bank</SectionTitle>
            <p className="text-sm text-muted">{interviewProblems} problems in the styles interviewers use: implement-it-from-scratch coding, open-ended system design, and theory questions with full solutions.</p>
            <div className="mt-4 grid gap-2">
              {BANK.map((b) => (
                <Link key={b.topic} to={`/practice?topic=${b.topic}`}>
                  <Button variant="secondary" className="w-full justify-between">
                    <span className="inline-flex items-center gap-2">
                      <Icon name={b.icon} className="h-4 w-4" /> {b.label}
                    </span>
                    <ArrowRight className="h-4 w-4" />
                  </Button>
                </Link>
              ))}
            </div>
          </Card>
          <div className="flex items-start gap-3">
            <Mascot size={64} mood="think" />
            <SpeechBubble>Interviewers care how you think. State your assumptions, check tensor shapes as you go, and say why you chose a metric before you compute it.</SpeechBubble>
          </div>
        </div>
      </div>
    </div>
  );
}
