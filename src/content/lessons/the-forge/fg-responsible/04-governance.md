---
id: governance
title: AI Governance
summary: How organisations decide what to build and answer for it. Model cards and datasheets, impact assessments and risk frameworks, human oversight and contestability, regulation in outline, audits and accountability, and building governance into the tools.
minutes: 20
xp: 80
tags: responsible ai, governance, model cards, regulation, risk management
added: 0.5.0
---

Governance is how an organisation decides which AI systems to build, how to build them, and who answers for them. It turns the ideas in this module into routine practice and, increasingly, into legal obligations.

## Documentation that travels with the model

- **Model cards** describe a trained model: its intended uses and out-of-scope uses, its training data, its evaluation (broken down by relevant groups and conditions), its limitations, ethical considerations, and its owners.
- **Datasheets for datasets** describe a dataset: why it was created, what's in it, how it was collected and labelled, consent, recommended uses, and how it's maintained.
- **System cards** describe a whole application, because a model's behaviour depends on the safeguards, prompts and interface around it.

Keep them versioned alongside the model in the registry, so the documentation always matches what's deployed.

## Risk management

Start with an **impact assessment** before building: who's affected, what could go wrong (including deliberate misuse), how likely and how severe it is, what will reduce the risk, how you'll monitor it, and whether to build the system at all.

Two widely used frameworks give structure:

- The **NIST AI Risk Management Framework** organises the work into four functions: *govern* (culture, roles and policies), *map* (context and risks), *measure* (assess and track them) and *manage* (prioritise and act).
- **ISO/IEC 42001** specifies a management system for AI that organisations can be certified against.

Match the effort to the stakes: a film recommender needs a lighter process than a system that screens job applicants.

## Human oversight

- **Human in the loop**: a person approves each decision.
- **Human on the loop**: the system acts, and a person monitors and can intervene.
- **Human out of the loop**: fully automated.

Oversight only works if it's real. People tend to over-trust automated suggestions (**automation bias**), so reviewers need time, training, useful information such as explanations and confidence, and the authority to disagree. Affected people should be able to find out that a decision was automated, understand its main reasons, and **contest** it with a human.

## Regulation, in outline

Laws differ between countries and change quickly, so treat this as orientation, not legal advice.

- **The EU AI Act** takes a risk-based approach. A few practices are banned outright, such as social scoring. **High-risk** uses, including hiring, credit scoring, education, access to essential services, critical infrastructure and law enforcement, must meet requirements on risk management, data quality, documentation, logging, transparency, human oversight, accuracy and robustness. Some systems carry transparency duties: people must be told when they're talking to an AI, and generated media must be marked. Providers of general-purpose models have had obligations of their own since August 2025. The rest phase in over several years: a 2026 amendment moved the high-risk rules to December 2027 for standalone systems, and to August 2028 for AI built into regulated products such as medical devices.
- **Data-protection law**, such as the GDPR, applies whenever personal data is involved, including rights concerning decisions made solely by automated means with significant effects.
- **Sector and local rules** add more: anti-discrimination law in lending and employment, requirements to give the reasons for refusing credit, and, in New York City, mandatory bias audits for automated hiring tools.

## Audits and accountability

- Every model has a **named owner**, and the organisation keeps an **inventory** of the models it runs.
- **Approval gates** in the release process check documentation, evaluations and sign-offs.
- **Audits**, internal or independent, test high-risk systems against their documentation and the law.
- **Incidents** are tracked like outages: what happened, who was affected, what changed.
- Models are **retired deliberately**, including their data and the downstream systems that depend on them.

## Building it into the tools

Governance that lives only in documents gets skipped. Governance built into the pipeline gets followed: fairness and slice metrics in the release gate, model cards generated from the registry, decision logs kept for audits, and scheduled reviews. The goal is to make the responsible path the easy one.

:::reveal A team wants to launch a model that ranks applicants for a loan. What would you ask before it ships?
Who is affected and how badly a wrong decision hurts them; whether the training labels and data reflect past discrimination; which fairness criteria matter here, and what the model's gaps are for each relevant group and its intersections; how applicants will learn the reasons for a refusal and appeal it; who reviews borderline or contested cases, and whether they have the time and information to disagree with the model; which laws apply; what is monitored in production and who is alerted; and who owns the model, with a plan to roll it back.
:::

:::quiz
Q: Which of these belong in a model card? (Select all that apply.)
+ Intended uses, and uses it isn't suitable for
+ Evaluation results broken down by relevant groups
+ Known limitations
- The full training code
E: A model card summarises what a model is for, how it was evaluated, and where it falls short.

Q: Under the EU AI Act's risk-based approach, which of these uses is treated as high-risk?
+ Screening job applicants
- Recommending films
- Filtering spam
- Suggesting the next word in a text editor
E: Employment decisions are listed among high-risk uses; the others pose little risk to people's rights.

Q: What is automation bias?
+ People's tendency to over-trust automated suggestions
- A model's tendency to favour inputs that were produced by another automated system
- Bias introduced by automatic labelling
- The preference of engineers for automated tests
E: It's why human oversight needs time, training, information and authority to disagree.

Q: A team proposes an AI system that affects people's access to credit. What should come first?
+ An assessment of its impact on people
- Training the most accurate model possible
- A press release
- Choosing a cloud provider that can host it
E: It asks who's affected, what can go wrong, and how that will be mitigated and monitored. Risk assessment shapes every later decision, including whether to build the system.

Q: Why build governance checks into the ML pipeline rather than relying only on a policy document?
+ Automated checks run on every release, while documents are easy to skip
- Pipelines are cheaper to write than documents
- Regulators only accept pipeline checks
- Documents can't describe models
E: Making the responsible path the easy one is what makes it stick.
:::
