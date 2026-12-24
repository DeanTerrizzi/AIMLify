---
id: behavioral-research-talks
title: Behavioural Rounds, Research Talks and Take-Homes
summary: The non-coding rounds that decide close calls. Building a story bank with STAR, AI-specific behavioural and responsibility questions, giving a research talk, discussing papers, completing take-homes well, and questions to ask.
minutes: 16
xp: 50
tags: interviews, behavioural, research talk, take-home, careers
---

Technical skill gets you to the final round; the non-coding rounds often decide the outcome. Companies want people who collaborate, handle ambiguity, learn from mistakes and make responsible decisions about systems that affect real users. These rounds reward preparation as much as any coding round.

## Behavioural interviews

Interviewers ask about past behaviour because it predicts future behaviour: "Tell me about a time you disagreed with a teammate", "…a project that failed", "…when you had to decide with incomplete data".

Answer with **STAR**:

- **Situation**: one or two sentences of context.
- **Task**: what you were responsible for.
- **Action**: what **you** did, in detail. This is the heart of the answer, so say "I", not just "we".
- **Result**: the outcome, with numbers where possible, plus what you learned.

Build a **story bank** of eight to ten stories you can adapt: a technical win, a failure and what changed afterwards, a conflict resolved, leading without authority, learning something fast, a hard trade-off, pushing back on a bad idea, delivering under a deadline, helping a teammate. Practise each until it takes about two minutes. Read the company's stated values; many companies structure their behavioural rounds around them.

## AI-specific questions

Expect questions on responsible practice, and answer them concretely:

- "Your model performs worse for one group of users. What do you do?" Measure it per group, find the cause (data coverage, labels, features), set fairness criteria with stakeholders, fix and monitor.
- "A stakeholder wants to launch despite a failing evaluation." Quantify the risk, propose a safer path such as a smaller rollout or guardrails, and escalate clearly if needed.
- Data privacy, consent and the use of user data for training.
- At frontier labs, **why** you want to work on advanced AI, and your views on its risks and benefits. Thoughtful, honest answers matter more than any particular position.

## Research talks

Research roles often include a 45 to 60 minute **job talk** on your past work. A reliable structure:

1. **The problem** and why it matters, for a broad audience.
2. **The key idea**, with intuition before details.
3. **Evidence**: main results, ablations, honest error bars.
4. **Limitations** you'd fix next.
5. **Future directions** and how they connect to the team's work.

Rehearse with friends from outside your sub-field, cut slides ruthlessly, and prepare for interruptions: questions mid-talk are a good sign.

## Paper discussions

Some rounds hand you a paper, or ask about one you've read. Summarise the claim, the method and the evidence, then critique it with the questions from the Reading Papers lesson: baselines, variance, ablations, compute, evaluation. Propose a follow-up experiment. Interviewers look for critical thinking and research taste.

## Take-home assignments

- **Time-box it** to the suggested effort. Overdoing it rarely helps and may count against you.
- **Write a README**: how to run it, the approach, key decisions and trade-offs, results with an honest evaluation, and what you'd do with more time.
- **Code quality counts**: structure, tests for the core logic, a fixed random seed, pinned dependencies.
- Expect to discuss and extend it live in a follow-up interview.

## Questions to ask them

Your questions are evaluated too, and they're your chance to evaluate the team. Good ones: How do you evaluate models before launch? How often do models ship, and who decides? What does the data and compute access look like? What did the last person in this role struggle with? How is on-call handled?

:::quiz
Q: In a STAR answer, which part deserves the most detail?
+ Action: what you personally did
- Situation: the team, the company and the history of the project
- Task
E: The action shows your judgement and skills; keep the context brief.

Q: Why prepare a bank of eight to ten stories?
+ A few good stories fit most questions
- Interviewers ask exactly ten questions
- To memorise word-for-word scripts for each
E: Practise them until they're natural, not scripted.

Q: What should a take-home README include? (Select all that apply.)
+ How to run it, the approach and key trade-offs
+ Results with an honest evaluation and next steps
- An apology for not spending a whole week on it
E: The README shows how you think and communicate.

Q: Your model performs worse for one user group. What's the best first step?
+ Measure performance per group, then find the cause
- Ignore it if overall accuracy is high, since every model is better for some groups than others
- Remove the group from the test set
E: Measure, diagnose, agree criteria with stakeholders, fix, then monitor.
:::
