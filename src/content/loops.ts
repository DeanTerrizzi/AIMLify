/**
 * Interview loops: a full "onsite" for each role, as timed rounds in a row. Coding and quiz rounds are
 * marked automatically; design, behavioural and talk rounds are self-graded against a rubric after you
 * see a model answer, which is how most candidates practise them anyway.
 */
import type { ReadinessRoleId } from './projectFormat';
import type { Slot } from '@/lib/rounds';

export type LoopRound =
  | { kind: 'coding'; title: string; minutes: number; slots: Slot[]; fallback?: Slot[] }
  | { kind: 'quiz'; title: string; minutes: number; topics: string[]; count: number }
  | { kind: 'design'; title: string; minutes: number; topics: string[] }
  | { kind: 'behavioural'; title: string; minutes: number; prompts: 'behavioural' | 'research'; count: number }
  | { kind: 'talk'; title: string; minutes: number };

export interface LoopDef {
  role: ReadinessRoleId;
  title: string;
  blurb: string;
  rounds: LoopRound[];
  /** Lessons to revisit for each round kind when it goes badly. */
  study: Partial<Record<LoopRound['kind'], string>>;
}

export const LOOPS: LoopDef[] = [
  {
    role: 'ml-engineer',
    title: 'ML Engineer',
    blurb: 'A coding round, ML breadth, an ML system design and a behavioural round: the shape of most ML-engineering onsites.',
    rounds: [
      { kind: 'coding', title: 'Coding', minutes: 35, slots: [{ topics: ['coding', 'algorithms'] }] },
      { kind: 'quiz', title: 'ML breadth', minutes: 15, topics: ['ml-fundamentals', 'evaluation', 'deep-learning'], count: 8 },
      { kind: 'design', title: 'ML system design', minutes: 35, topics: ['system-design'] },
      { kind: 'behavioural', title: 'Behavioural', minutes: 15, prompts: 'behavioural', count: 2 },
    ],
    study: { coding: 'coding-rounds', quiz: 'ml-breadth-rounds', design: 'ml-design-framework', behavioural: 'behavioral-research-talks' },
  },
  {
    role: 'ai-engineer',
    title: 'AI Engineer',
    blurb: 'An AI-assisted coding round, LLM depth, an LLM system design and a behavioural round.',
    rounds: [
      { kind: 'coding', title: 'AI-assisted coding', minutes: 30, slots: [{ assisted: true }], fallback: [{ topics: ['coding'] }] },
      { kind: 'quiz', title: 'LLMs in depth', minutes: 15, topics: ['llms', 'ai-engineering', 'evaluation'], count: 8 },
      { kind: 'design', title: 'LLM system design', minutes: 35, topics: ['ai-engineering', 'system-design'] },
      { kind: 'behavioural', title: 'Behavioural', minutes: 15, prompts: 'behavioural', count: 2 },
    ],
    study: { coding: 'coding-rounds', quiz: 'ml-breadth-rounds', design: 'system-design-rounds', behavioural: 'behavioral-research-talks' },
  },
  {
    role: 'infra',
    title: 'ML Infrastructure',
    blurb: 'Algorithms, systems and napkin maths, an infrastructure design and a behavioural round.',
    rounds: [
      { kind: 'coding', title: 'Algorithms', minutes: 35, slots: [{ topics: ['algorithms'] }] },
      { kind: 'quiz', title: 'Systems & napkin maths', minutes: 15, topics: ['napkin', 'mlops', 'deep-learning', 'data-systems', 'gpu-efficiency'], count: 8 },
      { kind: 'design', title: 'Infrastructure design', minutes: 35, topics: ['system-design', 'mlops', 'data-systems'] },
      { kind: 'behavioural', title: 'Behavioural', minutes: 15, prompts: 'behavioural', count: 2 },
    ],
    study: { coding: 'coding-rounds', quiz: 'ml-breadth-rounds', design: 'system-design-rounds', behavioural: 'behavioral-research-talks' },
  },
  {
    role: 'researcher',
    title: 'Research Scientist',
    blurb: 'ML coding, a theory round, a research talk and a research-fit conversation.',
    rounds: [
      { kind: 'coding', title: 'ML coding', minutes: 35, slots: [{ topics: ['coding'] }] },
      { kind: 'quiz', title: 'Theory', minutes: 15, topics: ['math', 'probability', 'deep-learning', 'theory', 'generative', 'rl'], count: 8 },
      { kind: 'talk', title: 'Research talk', minutes: 25 },
      { kind: 'behavioural', title: 'Research fit', minutes: 15, prompts: 'research', count: 2 },
    ],
    study: { coding: 'coding-rounds', quiz: 'ml-breadth-rounds', talk: 'behavioral-research-talks', behavioural: 'behavioral-research-talks' },
  },
  {
    role: 'data-scientist',
    title: 'Data Scientist',
    blurb: 'Data coding, statistics and experiments, a product case and a behavioural round.',
    rounds: [
      { kind: 'coding', title: 'Data coding', minutes: 30, slots: [{ topics: ['data', 'coding'] }] },
      { kind: 'quiz', title: 'Statistics & experiments', minutes: 15, topics: ['probability', 'data', 'evaluation', 'causal', 'stat-learning'], count: 8 },
      { kind: 'design', title: 'Product case', minutes: 30, topics: ['data', 'causal', 'system-design'] },
      { kind: 'behavioural', title: 'Behavioural', minutes: 15, prompts: 'behavioural', count: 2 },
    ],
    study: { coding: 'coding-rounds', quiz: 'ab-testing', design: 'ml-design-framework', behavioural: 'behavioral-research-talks' },
  },
];

export const loopByRole: Record<string, LoopDef> = Object.fromEntries(LOOPS.map((l) => [l.role, l]));

export interface Prompt {
  id: string;
  text: string;
}

export const BEHAVIOURAL_PROMPTS: Prompt[] = [
  { id: 'b-proud', text: 'Tell me about a project you are proud of. What exactly was your part, and what would you do differently now?' },
  { id: 'b-failure', text: 'Describe a time a model or system you built failed, in testing or in production. How did you find out, and what did you change?' },
  { id: 'b-disagree', text: 'Tell me about a disagreement with a teammate over a technical decision. How was it resolved?' },
  { id: 'b-messy', text: 'Describe a time you had to deliver something useful with incomplete or messy data.' },
  { id: 'b-explain', text: 'Tell me about a time you explained a technical result to people without a technical background. What did you leave out, and why?' },
  { id: 'b-flaw', text: 'Describe a time you found a flaw in someone else’s analysis or model. How did you raise it?' },
  { id: 'b-speed', text: 'Tell me about a time you had to choose between shipping quickly and doing it properly.' },
  { id: 'b-learn', text: 'Tell me about something you had to learn fast because a project needed it. How did you go about it?' },
  { id: 'b-negative', text: 'Describe a project that did not work. What did you learn, and what did you do with what you learned?' },
  { id: 'b-eval', text: 'Tell me about a time an evaluation or experiment changed a decision, yours or your team’s.' },
  { id: 'b-priorities', text: 'Describe a time you had far more work than time. How did you decide what to drop?' },
  { id: 'b-feedback', text: 'Tell me about the most useful critical feedback you have received. What changed afterwards?' },
  { id: 'b-process', text: 'Tell me about a time you improved a process, tool or habit for the people around you.' },
  { id: 'b-ethics', text: 'Describe a decision where possible harm to users, or fairness, was part of the question. What did you do?' },
  { id: 'b-ambiguity', text: 'Tell me about a time the goal itself was unclear. How did you turn it into something you could build and measure?' },
  { id: 'b-ownership', text: 'Describe something you took ownership of that was not formally your job.' },
];

export const RESEARCH_PROMPTS: Prompt[] = [
  { id: 'r-agenda', text: 'What research question would you most like to work on here, and why is now the right time for it?' },
  { id: 'r-disagree', text: 'Describe a well-known paper whose conclusion you doubt. How would you test your doubt?' },
  { id: 'r-negative', text: 'Tell me about a negative or surprising result you got. What did you do with it?' },
  { id: 'r-scope', text: 'Tell me about a time you had to cut the scope of a research project. How did you choose what to keep?' },
  { id: 'r-collab', text: 'Describe a research collaboration that went well and one that did not. What made the difference?' },
  { id: 'r-impact', text: 'Which of your results has had the most effect on other people’s work, and how do you know?' },
];

export const TALK_PROMPTS: Prompt[] = [
  { id: 't-own', text: 'Present a project of your own (an AIMLify project counts) as a ten-minute research talk: the problem, the idea, the evidence and the limitations.' },
  { id: 't-paper', text: 'Pick a landmark paper (attention, dropout, Adam, batch norm, diffusion) and present it as if you were its author giving a job talk.' },
  { id: 't-proposal', text: 'Propose the research project you would run in your first six months here: the question, the method, and how you would know it worked.' },
];

export const RUBRICS: Record<'design' | 'behavioural' | 'talk', string[]> = {
  design: [
    'Clarified the goal, the users and the constraints (scale, latency, budget) before designing',
    'Turned the business goal into an ML objective with offline and online metrics',
    'Covered the data: sources, labels, features and how to avoid leakage',
    'Proposed a simple baseline first, then a stronger model, with reasons',
    'Described serving: batch or online, the latency budget, caching and fallbacks',
    'Planned evaluation and launch: offline tests, an A/B test or canary, guardrail metrics',
    'Covered monitoring and iteration: drift, feedback loops, retraining',
    'Discussed trade-offs and failure modes out loud',
  ],
  behavioural: [
    'Set the scene in a sentence or two: the situation and why it mattered',
    'Made my own actions clear (“I”, not only “we”)',
    'Gave specifics: numbers, tools, decisions and trade-offs',
    'Stated a concrete result, measured if possible',
    'Reflected on what I learned or would do differently',
    'Kept it to about two minutes',
  ],
  talk: [
    'Opened with the problem and why it matters, within a minute',
    'Stated the key idea or hypothesis plainly',
    'Explained the method at the right depth for a mixed audience',
    'Showed evidence: baselines, ablations, error bars or seeds',
    'Was honest about limitations and negative results',
    'Ended with the takeaway and the next open question',
    'Answered one hard question I imagined an audience member asking',
  ],
};
