---
track: output-layer
title: Output Layer exam
minutes: 40
questions: 30
coding: 0
pass: 70
---
This exam tests interview judgement. Most questions are scenarios: an interviewer's prompt, a situation in a hiring process, or a choice about your portfolio. You choose the response a strong candidate would give. There are no trick questions, but more than one option often sounds plausible. Pick the *best* one.

:::topic careers ol-breaking-in Roles & hiring
Q: A job posting asks for "experience building RAG pipelines, prompt evaluation, and tool-calling agents on top of hosted LLMs". Which role is this most likely to be?
+ AI engineer
- Research scientist
- ML infrastructure engineer
- Data analyst
E: Building products on foundation models (retrieval, evaluation, tools) is the core of AI engineering.

Q: A posting emphasises "distributed training, GPU kernel performance, and inference serving at scale". Which role?
+ ML infrastructure (or systems) engineer
- Data scientist
- AI product manager
- Research scientist focused on theory
E: Performance, distributed systems and serving are infrastructure work.

Q: You have a strong software background but no ML job yet. Which plan is most likely to get you interviews for ML engineer roles?
+ Build two or three end-to-end ML projects with real evaluation, publish them, and apply with a resume that leads with them
- Collect as many online course certificates as possible
- Wait until you've finished a PhD
- Apply only to frontier AI labs
E: Hiring managers want evidence you can ship ML. Projects you can talk through in depth beat certificates.

Q: Which statement about degrees and research roles is most accurate?
+ Research roles often want a PhD or papers; engineering roles want shown skill
- No AI role ever requires a degree
- A PhD is required for every ML job, because interviews are built around research
- Degrees matter only for data analyst roles
E: Expectations vary by role and company. Research positions often filter on research output; engineering roles weigh shipped work more.

Q: You get a recruiter screen for an ML role. What is its main purpose from the company's side?
+ Checking basic fit, and how clearly you explain your work
- Testing advanced maths, so that weak candidates drop out early
- Deciding your final offer
- Reviewing your code line by line with a member of the team
E: Screens filter for fit and communication. Prepare a crisp two-minute story of your background and why this role.

Q: Your resume lists "Worked on a recommendation model". Which rewrite is strongest?
+ "Built a recommender that raised click-through by 6% in an A/B test"
- "Responsible for recommendation tasks across several important products and teams"
- "Used Python, TensorFlow and SQL to work on a large-scale recommendation model"
- "Passionate about recommendations, with a strong interest in deep learning"
E: Strong bullets name what you built, how, and the measured impact.

Q: An offer arrives with a tight deadline, and you're mid-process with another company you prefer. What's the most professional move?
+ Thank them, ask for a reasonable extension, and tell your preferred company you have an offer and a timeline
- Accept immediately and keep interviewing secretly
- Ignore the deadline
- Decline the offer to keep things simple
E: Companies expect candidates to manage parallel processes. Being transparent about timelines often speeds up the other process.

Q: How should you approach negotiating an ML job offer?
+ Be polite and specific, and back each request with honest market data
- Never negotiate; it looks greedy
- Ask for double at once, so that whatever they answer with will feel like a win
- Negotiate only the start date
E: Reasonable negotiation is normal. Know the components (base, bonus, equity, level) and which matter most to you.

Q: You were rejected after a final round. What's the most useful response?
+ Ask for feedback, note what to improve, and keep applying
- Argue the decision, pointing out where the interviewers went wrong
- Stop applying for a few months, until you're sure you'd pass
- Assume the process was unfair
E: Rejection is normal even for strong candidates. Each loop is practice and information.

Q: At a large tech company, how is ML work usually organised?
+ Product teams own models, with shared platform teams
- One central team builds every model, and product teams request them
- ML is always outsourced, so that product teams can focus on features
- Each engineer works alone on a model, from the data to the servers
E: A common pattern pairs embedded ML engineers with shared platforms for training, features and serving.

Q: Why might a candidate choose an AI-native startup over a big tech company?
+ Broader scope and faster ownership, for more risk and less structure
- Startups always pay more cash, because they have fewer people to share it between
- Startups never require interviews
- Big tech companies don't use ML
E: Each path has trade-offs. Weigh scope, learning, stability and compensation.

Q: An interviewer asks "Why this company?". Which answer is strongest?
+ One that links their product or problem to your own skills
- "I want to work in AI, and your company is one of the best known"
- "The salary is good, and I've heard that the benefits are too"
- "Any company is fine"
E: Specificity shows genuine interest and that you've thought about where you'd add value.

Q: You're asked about a gap or a career switch on your resume. What's the best approach?
+ Explain it briefly and honestly, then move on to what you learned
- Avoid the question, and steer back to the job you're most proud of
- Invent a job to cover it, as long as nobody could easily check the dates
- Apologise at length, so they can see that you take the gap seriously
E: Interviewers mostly want a coherent, honest story. Keep it short and forward-looking.

Q: Which signal do ML hiring loops typically weigh most heavily?
+ Clear evidence you can solve realistic problems end to end and explain your reasoning
- Years of experience alone
- The number of frameworks you've used
- A polished personal website
E: Loops are designed to observe problem-solving: coding, ML judgement, design and communication.

Q: A take-home assignment says "use any tools you like, including AI assistants". How should you treat that?
+ Use them sensibly, but make sure you understand and can defend every line, and say how you used them
- Paste the prompt into an assistant and submit whatever comes back
- Refuse to use any tools to look more skilled
- Ask someone else to do it
E: You'll be asked to explain your choices. Tools are fine; outsourcing your understanding isn't.
:::

:::topic coding ol-interviews Coding rounds
Q: In a coding interview you're given a problem. What should you do before writing code?
+ Restate it, ask about edge cases and sizes, and outline an approach
- Start typing immediately to save time
- Ask the interviewer for the solution
- Write tests for every possible input, so that the code can be checked as you go
E: Clarifying first avoids solving the wrong problem and shows structured thinking. The complexity tells you whether the approach can work at the stated size.

Q: The input has up to $10^5$ elements. Your first idea is $O(n^2)$. What's the best next step?
+ Mention it, then look for $O(n \log n)$ or $O(n)$
- Implement the $O(n^2)$ solution, since correctness matters more than speed
- Ask for a smaller input that your first idea could handle
- Switch programming language
E: Use constraints as hints. With $10^5$ inputs, think sorting, hashing, two pointers or a heap. An $O(n^2)$ solution would need $10^{10}$ operations, which is far too slow.

Q: You need the $k$ largest of $n$ numbers, with $k \ll n$. Which approach is most efficient in general?
+ A min-heap of size $k$: $O(n \log k)$
- Sort everything: $O(n \log n)$
- Nested loops: $O(nk)$
- Binary search on the unsorted array
E: The heap keeps only the current top $k$, which is ideal for streams or large $n$.

Q: An ML coding round asks you to implement k-means. What matters most to the interviewer?
+ Correct core steps, handled edge cases and a clear explanation
- Importing scikit-learn, since nobody writes k-means by hand at work
- Writing as much code as possible, to show how quickly you can type
- Memorising the original paper's notation and using it in your code
E: ML coding rounds check that you understand the algorithm well enough to implement it cleanly.

Q: You're stuck halfway through a coding problem. What should you do?
+ Say where you're stuck, and try a smaller example or a simpler version
- Stay silent until you have the answer, so you don't give away that you're stuck
- Give up and move on
- Change the problem
E: Interviewers can only help, and score your reasoning, if they can hear it. A working simpler solution beats an unfinished perfect one.

Q: You finish your solution with 10 minutes left. What's the best use of the time?
+ Check edge cases, and state the time and space complexity
- Ask to end early
- Rewrite it in another language, to show how much you know
- Add comments to every line, so that the interviewer can follow
E: Self-testing catches bugs before the interviewer does and shows engineering discipline.

Q: Which data structure gives $O(1)$ average-time membership checks?
+ A hash set
- A sorted list
- A linked list
- A binary heap
E: Hashing gives constant expected time. Sorted lists need binary search, at $O(\log n)$.

Q: An interviewer asks you to compute a running median over a stream. Which approach is standard?
+ Two heaps: a max-heap for the lower half and a min-heap for the upper half, kept balanced
- Re-sort all numbers after each insertion
- Keep only the last value
- A single queue
E: Each insertion costs $O(\log n)$ and the median is always at the top of one or both heaps.

Q: In an AI-assisted coding round, the interviewer lets you use an assistant. What are they likely evaluating?
+ How well you direct it, check its output and catch mistakes
- How fast you can type prompts, compared with writing the code yourself
- Whether you can avoid writing any code, even for the smallest changes
- How many tools you can open at once without losing track of the task
E: The skill being measured shifts from typing code to specifying, verifying and owning it.

Q: Your solution passes the example but the interviewer hints at a bug. What's the best response?
+ Test unusual inputs, such as empty lists, until you find what breaks
- Insist that the code is correct, because it passed the example they gave you
- Start over from scratch
- Ask them to fix it
E: Hints are help. Systematic edge-case testing is what they want to see.
:::

:::topic ml-rounds ol-interviews ML breadth & depth rounds
Q: An interviewer asks: "Your model has 99% accuracy on a fraud dataset. Is it good?" What's the best answer?
+ "It depends how rare fraud is, and on what each error costs"
- "Yes: 99% is excellent, and few production models do any better"
- "No: accuracy is always useless, so the model must be worthless"
- "Only if it was trained for long enough"
E: Strong answers question the metric against the class balance and the business costs. If 1% of transactions are fraud, always predicting "no fraud" scores 99%.

Q: "How would you handle a severely imbalanced classification problem?" Which answer is most complete?
+ Choose a cost-based metric, weight or resample classes, and tune the threshold
- Always oversample until the classes are balanced, because models need equal classes
- Use accuracy as the metric and train for longer, until the rare class is finally learned
- Remove most of the majority class, because those examples teach the model very little
E: The best answers start with the evaluation and decision threshold, then mention training-side techniques as options, not dogma.

Q: "Explain the bias–variance trade-off." Which answer shows depth?
+ Define both, link them to model flexibility, and show how to diagnose them
- "Bias is bad and variance is good"
- "It's about the bias term in linear regression, and how much it varies from run to run"
- "Bigger models are always better"
E: Interviewers look for definitions, diagnosis, remedies, and awareness of where the classical picture breaks down. Double descent in large networks is the usual example.

Q: In a project deep dive, the interviewer asks why you chose XGBoost over a neural network. What makes a strong answer?
+ Reasons based on the data, the costs and the baselines you tried
- "XGBoost is always better, so there was no need to try anything else"
- "My manager told me to, and I didn't want to question the decision"
- "I didn't know neural networks"
E: Deep dives probe whether you made decisions deliberately and measured alternatives.

Q: You don't know the answer to a technical question. What's the best response?
+ Say so honestly, then reason from what you do know towards a sensible answer
- Bluff confidently
- Change the subject
- Say "I'll look it up later" and stop
E: Interviewers value honest reasoning. Bluffing is easy to spot and damages trust.

Q: "How would you detect data leakage?" Which answer is strongest?
+ Check strong features and their timestamps, and compare offline with online
- "Leakage can't be detected, so the best you can do is hope that it's small"
- "Use a bigger test set, because leakage only ever shows up in small samples"
- "Check the model's parameter count: a model with few parameters can't leak"
E: Concrete checks plus prevention (point-in-time features, pipelines inside cross-validation) show practical experience.

Q: "Why does batch norm help training?" What's a good, honest answer?
+ It stabilises the scale of activations and allows higher learning rates; the exact reasons are debated, with smoother optimisation landscapes a leading explanation
- "It removes all overfitting"
- "It makes the model smaller"
- "It reduces internal covariate shift, and that is definitely the full story"
E: Good candidates give the practical benefits and acknowledge where the explanation is still debated.

Q: An interviewer asks how you'd evaluate a RAG chatbot. Which answer is best?
+ Measure retrieval and answers separately, on a labelled set of questions
- "Ask users if they like it, and keep the version that gets the most thumbs up"
- "Measure the model's perplexity"
- "Check that it responds quickly"
E: Decomposing the system and measuring each stage is the hallmark of a strong evaluation answer.

Q: "Your model's offline AUC improved, but the online A/B test showed no gain. Why might that be?" Which answer is most insightful?
+ Leakage, selection bias, or a metric that misses the business goal
- "A/B tests are always wrong when they disagree with the offline metric"
- "The model needed more epochs, which would have raised both numbers"
- "AUC can't improve"
E: Offline–online gaps are common. Listing concrete mechanisms shows production experience.

Q: When explaining a complex topic in an interview, what helps most?
+ Start with the intuition and one concrete example
- Begin with the most advanced maths, to show what you know
- Avoid examples, because they make the topic look simple
- Speak as fast as possible, so that you can cover everything
E: Layered explanations show understanding and let the interviewer choose how deep to go. Add the formal detail if they want it.
:::

:::topic design-rounds ol-interviews System design rounds
Q: You're asked to "design a system to detect spam comments". What should the first minutes cover?
+ Requirements: scale, latency, the cost of errors and the labels you have
- Choosing a transformer model
- Drawing the database tables, because every later component will read from them
- Estimating GPU memory
E: Requirements decide everything downstream. Interviewers watch whether you ask before you build.

Q: In an ML system design round, which architecture choice for a large catalogue recommender shows good judgement?
+ A fast candidate-generation stage (embeddings and ANN) followed by a heavier ranking model on a few hundred candidates
- One large model scoring every item for every request
- Sorting items by popularity only
- Training a new model per user
E: Splitting recall and precision across two stages is the standard way to meet latency budgets at scale.

Q: The interviewer asks how you'd get labels for a content-moderation model. Which answer is strongest?
+ Human review with clear guidelines, plus checks on the labels
- "Scrape the internet, since it must hold millions of examples"
- "Assume that all reported posts are bad, and the rest are fine"
- "Labels aren't needed"
E: Label strategy is often the hardest part. Discussing quality and cost shows maturity. User reports can serve as weak signals, and active learning picks the examples most worth labelling.

Q: Which part of a system design answer is most often forgotten?
+ Monitoring, retraining and handling failures after launch
- The model's name
- The programming language
- The colour of the dashboards
E: Production systems drift and break. Interviewers reward candidates who plan for life after launch.

Q: An interviewer asks how many GPUs you need to serve 1,000 requests per second if one GPU handles 50 per second at the latency target. What's a good answer?
+ About 20 at peak, plus headroom for spikes and failures
- Exactly 20, because 1,000 divided by 50 leaves no remainder
- One very large GPU, because a single machine is easier to run
- It can't be estimated until the system has been built and tested
E: Quick, explicit estimates with stated assumptions and headroom are what napkin maths in design rounds looks for.

Q: In an LLM system design question (for example, a support assistant), what should you discuss beyond the model?
+ Retrieval, guardrails, handing over to people, evaluation and cost
- Only which LLM is largest
- How to train an LLM from scratch on the company's own documents and tickets
- The user interface's fonts
E: LLM systems are mostly the scaffolding around the model, and that's where the design choices are.

Q: The interviewer pushes back on your design: "This won't meet the 50 ms latency budget." What's the best response?
+ Find the bottleneck, and propose fixes such as caching
- Defend the original design, because changing it looks indecisive
- Say latency doesn't matter as long as the answers are good
- Start over completely
E: Pushback is an invitation to iterate. Responding with trade-offs shows the collaboration they're assessing.

Q: How should you evaluate a new ranking model before full launch?
+ Offline metrics first, then an A/B test with guardrails
- Offline metrics only, because they use far more data than a test
- Ask a few colleagues to compare its results with the old ones
- Deploy it to everyone, and watch whether the complaints go up
E: Offline evaluation filters candidates; online experiments confirm real impact.

Q: Your design uses user features computed by a daily batch job, but the product needs to react to activity in the last minute. What should you propose?
+ A streaming path for the few features that must be fresh
- Recompute every feature every second, so that nothing is ever out of date
- Ignore recent activity
- Retrain the model every minute
E: Mix freshness levels deliberately, and only where they matter. Keep training and serving consistent for both.

Q: Which closing summary in a design round is strongest?
+ The design, its main risks, and what you'd build first
- "That's everything", so that you don't repeat what you've said
- A list of every technology you mentioned, in order of importance
- Asking whether you passed
E: A crisp summary shows you can prioritise, which is a senior signal.
:::

:::topic behavioural ol-interviews Behavioural & research rounds
Q: "Tell me about a time a project failed." Which answer structure works best?
+ What happened, what you did about it and what you learned
- What the rest of the team did wrong, and how you tried to warn them
- Why nothing you've worked on has ever failed, with two examples
- How the project failed, leaving out your own role until they ask
E: Interviewers want ownership, learning and reflection, not perfection. The STAR structure (situation, task, action, result) keeps the story short.

Q: In a behavioural interview, why use "I" rather than "we" when describing your contribution?
+ The interviewer is assessing you, and "we" hides what you did
- "We" sounds arrogant, as if you were speaking for people who aren't in the room
- "I" is shorter
- It doesn't matter
E: Credit the team, but make your own decisions and contributions explicit.

Q: An interviewer asks about a disagreement with a colleague. What's the best kind of example?
+ One you resolved with data, while keeping a good relationship
- One where you proved them wrong in a meeting with the whole team there
- One where you avoided them afterwards, so that it couldn't happen again
- "I never disagree with anyone"
E: They're looking for constructive conflict and evidence-based decisions.

Q: For a research talk in an interview, what should you prepare?
+ A clear problem, your key idea, the evidence and its limits
- Every equation from your thesis, in the order you derived them
- A demo only, because slides make it harder to keep attention
- Slides with no results, so that nobody can argue with the numbers
E: Talks are judged on clarity, rigour and taste in problems, not on volume.

Q: In a paper-discussion round, the interviewer asks your opinion of a famous paper. What's best?
+ Say what it contributed, what its evidence shows and what it leaves open
- Praise it because it's famous
- Say you haven't read any papers
- Criticise everything about it, to show that you aren't impressed by its reputation
E: Critical, balanced reading is the core research skill being tested.

Q: Asked "What are you looking for in your next role?", which answer is strongest?
+ A goal that fits the role, such as owning models in production
- "A higher salary, because my current company pays below the market"
- "Anything really"
- "To leave my current job, which has changed a lot since I joined"
E: Specific, aligned answers signal motivation and fit.

Q: At the end of an interview you're asked "Do you have any questions for us?" Which is best?
+ "What's the hardest problem the team faces right now?"
- "No, I'm good: you've already told me everything that I need"
- "How soon can I take holiday, and how many days are there?"
- "Did I get the job, or are there still other candidates?"
E: Good questions show genuine interest and help you judge the role too.

Q: A take-home asks you to train a model, and the data has obvious quality problems. What should you do?
+ Handle them sensibly, and write down what you found and decided
- Ignore them to save time, because the reviewers already know about them
- Refuse to do the assignment
- Silently drop half the data
E: How you handle messy data is often the real test. Write down your judgement calls.
:::

:::topic conditions ol-conditions Interview conditions
Q: In an AI-assisted coding round, the assistant writes a function that passes the example in the prompt. What should you do next?
+ Read it critically, and test edge cases such as empty input
- Move straight on to the next part
- Ask the assistant whether its code is correct, and trust the answer
- Rewrite it from scratch, to show that you could have written it
E: These rounds test whether you can judge and verify code you didn't write, as much as whether you can produce it.

Q: What is differential testing?
+ Comparing a fast version with a slow, obviously correct one
- Testing the same code on different machines to see if results agree
- Comparing the code's speed before and after each change you make
- Asking two interviewers to review the code and comparing their notes
E: You run both on many random inputs, and shrink any disagreement to the smallest failing input. It's one of the quickest ways to check AI-written code under time pressure.

Q: A take-home task says it should take about 4 hours. You're near the limit with features left to build. What is the best move?
+ Scope down: deliver a working, well-documented core and write down what you would do next
- Keep working for as long as it takes
- Submit an unfinished, ambitious version without comment
- Ask for a week's extension
E: Graders look for judgement as much as output, and an honest scope note shows it.

Q: While doing a take-home, you notice the same customers appear in both the training and the test files. What should you do?
+ Deal with it, for example by splitting by customer, and explain it in the write-up
- Ignore it, because the data was provided
- Delete the test file
- Use the overlap, since it raises the score
E: Take-home data often contains planted problems, and spotting them is part of the test.

Q: Halfway through an interview loop, you think one round went badly. What is the best response?
+ Give the remaining rounds your full effort, as if it had gone well
- Tell the next interviewer about the bad round, so that they can allow for it
- Withdraw from the loop
- Ask to redo the round immediately
E: Many candidates who get offers believed one of their rounds went poorly. Rounds are scored separately, and one weak one doesn't necessarily decide the outcome.

Q: Suppose a loop required passing every one of 5 rounds, and you pass each independently with probability 0.8. What is the chance of passing them all?
= 0.328 ~ 0.005
E: $0.8^5 \approx 0.328$. Real loops are usually decided as a whole, but the arithmetic shows why consistency across rounds matters.

Q: An offer grants 40,000 shares vesting over 4 years, with a one-year cliff and monthly vesting after that. How many shares have vested after 18 months?
= 15000
E: At the cliff, a quarter vests: 10,000 shares. Then $40{,}000 / 48 \approx 833$ a month for 6 months adds 5,000, making 15,000.

Q: A startup offers stock options and quotes a valuation. Why might the options be worth much less than that suggests?
+ Investors are paid first, and later rounds dilute your share
- Options are always worthless
- Valuations are always understated, so that options look cheap to staff
- Options can only be sold back to the founders, at the price they choose
E: Ask about the preferences, the number of shares outstanding and the strike price, and value the options as a risky bet.

Q: You have a competing offer and want to negotiate. What is the best approach?
+ Share it honestly, and ask about specific parts of the offer
- Invent a higher competing offer, because they have no way to check
- Accept immediately, so that they don't think you're difficult to work with
- Threaten to walk away at once unless they double the base pay
E: Recruiters expect negotiation. Specific, honest requests are the ones that work.
:::

:::topic edge ol-edge Portfolio, resume & network
Q: Which portfolio project is most likely to impress an ML engineering hiring manager?
+ An end-to-end project with a real problem and an honest evaluation
- A Titanic survival notebook
- A collection of copied tutorials
- A project with impressive results but no code, because the code is confidential
E: Distinctive, complete, honestly evaluated projects stand out. Tutorials everyone has done do not.

Q: What should the top of a project's README include?
+ What it does, the headline result and how to run it
- The full development history, from the first commit onwards
- A list of every library used, with the version of each one
- A long personal introduction
E: Reviewers decide in seconds. Lead with the problem, the result and how to try it.

Q: How should you present a project's weaknesses?
+ Openly, with what you'd try next
- Hide them, unless an interviewer asks about them directly
- Claim there are none, because doubt makes you look junior
- Blame the dataset, since you didn't choose what was in it
E: Honest limitations signal maturity and make your claims more credible.

Q: Which networking approach is most effective for getting referrals?
+ Build genuine connections by contributing (open source, write-ups, meetups) and reaching out with specific, respectful messages
- Mass-messaging hundreds of strangers asking for referrals
- Only applying through job boards
- Waiting for recruiters to find you
E: Referrals come from people who've seen your work or had a real conversation with you.

Q: Contributing to an open-source ML library helps your profile because of what?
+ It produces public, reviewed code in a real codebase, and connections with maintainers
- It guarantees a job at the library's company
- Maintainers pay contributors
- It replaces the need for interviews
E: Merged pull requests show you can work in an existing codebase to someone else's standards.

Q: A resume for ML roles should usually be what length for an early-career candidate?
+ One page, focused on relevant, measurable work
- Three or more pages
- As long as possible
- Half a page with no details
E: Concise, relevant and quantified beats exhaustive.

Q: You have 16 weeks to prepare for ML interviews alongside a job. Which plan is most effective?
+ Balanced daily practice, one strong project and mock interviews
- Cram everything into the last two weeks, so that it's all fresh on the day
- Study only coding problems
- Read papers only
E: Spaced, balanced practice plus a showcase project and mock interviews covers what loops actually test.
:::
