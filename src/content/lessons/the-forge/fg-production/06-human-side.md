---
id: human-side
title: The Human Side of ML
summary: The people around a model. Designing products for predictions that are sometimes wrong, team structures and ownership, working with stakeholders under uncertainty, planning research-like work, and on-call and handover.
minutes: 18
xp: 70
tags: production, ux, teams, stakeholders, careers
added: 0.5.0
---

A model is only useful if people can work with it: the users who see its predictions, the stakeholders who depend on it, and the colleagues who'll run it after you. This part of the job decides more projects than any choice of architecture.

## Designing for predictions that are sometimes wrong

Every model makes mistakes, so design the product around them:

- **Show alternatives** when the model is unsure: three suggested replies instead of one, or "Did you mean…?" rather than silently rewriting a search query.
- **Let users correct it**, and log the corrections. They're some of your best training data.
- **Prefer consistency.** A menu that rearranges itself on every visit annoys people even if each arrangement is slightly "better". Sometimes a stable, slightly worse experience wins.
- **Fail smoothly.** When the main model is slow or down, fall back to a faster model, a cached answer or a simple rule within the latency budget, rather than an error.
- **Set expectations.** Tell users what the system can't do, and match the confidence of the interface to the confidence of the model.

## Who owns what

Two common team shapes:

- **Separate teams**: data scientists build models and hand them to an engineering or operations team to run. Handovers are slow, problems bounce between teams, and nobody owns the outcome end to end.
- **End-to-end ownership**: the people who build a model also deploy and run it. This works only with a strong platform that hides most of the infrastructure.

Most mature organisations move towards end-to-end ownership on top of a platform team, with specialists for the hardest parts.

## Working with stakeholders

- **Agree on success before starting**: the metric, the baseline to beat, and what "good enough to ship" means.
- **Translate metrics into their terms**: not "recall 0.82" but "we'd catch about 4 in 5 fraudulent orders and wrongly block about 1 order in 500".
- **Show a baseline early**, even a rule, so everyone sees what's achievable.
- **Be honest about uncertainty.** ML work is closer to research than to building a feature: you often can't know in advance whether a target is reachable.

## Planning research-like work

- Plan in **experiments**, not features: "in two weeks we'll know whether the new data source helps".
- Use **time-boxed spikes**, short explorations to test feasibility before committing.
- Set **stopping criteria** in advance, so a project that isn't working ends instead of drifting.
- Expect most of the effort to go into data, evaluation and deployment, not into the model.

## Running it for the long term

A model in production needs what any service needs:

- **A runbook**: what each alert means, how to check the inputs, and how to roll back.
- **On-call**: someone who can respond when monitoring fires, with the access and the documentation to act.
- **Documentation**: a model card, a log of the main design decisions and why they were made, and known limitations.

These are what let a team keep a model healthy after the people who built it have moved on. The next module covers the responsibilities that come with deploying models that affect people.

:::reveal A stakeholder asks for "99% accuracy by next month". How might you answer?
Don't just say yes or no. Ask what decision the model supports and what errors cost, because 99% accuracy can be trivial (if 99% of cases are negative) or impossible. Offer to measure a simple baseline within a week and report what it achieves, then agree on a target in terms of business outcomes, such as fraud caught and good customers blocked. Be explicit that the first month is partly exploration, and share what you learn as you go.
:::

:::quiz
Q: Your smart-reply model is unsure which reply a user wants. What's usually the best product design?
+ Offer a few suggestions and let the user choose
- Show the single most likely reply
- Show nothing until the model is certain
- Pick a reply at random
E: Alternatives turn uncertainty into choice, and the user's choice is useful feedback.

Q: Why can a slightly less accurate but consistent recommendation layout beat a constantly changing "optimal" one?
+ Users rely on things staying where they expect them
- Consistent layouts are always more accurate, because they collect more data
- Changing layouts costs more to compute
- Users can't tell the difference
E: User experience includes predictability, not just the accuracy of each prediction.

Q: Which statement explains recall 0.82 and precision 0.95 to a fraud-team manager in their terms?
+ "We'd catch about 4 in 5 frauds, and 1 in 20 of our flags would be wrong"
- "The F1 score is about 0.88, which balances the two numbers that you asked us about"
- "The area under the ROC curve is high, and so the flags can be sorted by their scores"
- "The model is 95% accurate"
E: Recall is the share of fraud caught; precision is the share of flags that are really fraud.

Q: What's the main weakness of handing finished models from a modelling team to a separate operations team?
+ Nobody owns the outcome end to end
- Models get too accurate for the teams that run them
- Operations teams can't run containers
- It makes models cheaper to serve
E: Problems bounce between the teams. End-to-end ownership on top of a strong platform avoids slow handovers.

Q: Why set stopping criteria before starting an ML project?
+ So a project that isn't working ends on evidence instead of drifting on
- To guarantee the project succeeds
- Because stakeholders require a fixed end date
- To avoid needing a baseline
E: Research-like work needs explicit decision points.
:::
