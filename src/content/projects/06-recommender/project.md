---
id: recommender
title: The Recommender
tagline: Build a film recommender from scratch, from popularity and item-to-item filtering to EASE and implicit ALS, then evaluate it the way production teams do and measure how much the usual shortcuts flatter it.
icon: Clapperboard
gradient: from-red-500 to-amber-400
hours: 5
roles: ml-engineer, data-scientist
repo: film-recommender
added: 0.5.0
---
Recommenders decide much of what people watch, buy and read, and they're among the most common machine learning systems in production. They're also easy to evaluate badly. Hold out the wrong views and every model looks better than it is. Rank against a small sample of films and the numbers measure something other than what users see. Report accuracy alone and you'll miss a model that shows everyone the same ten films.

You'll build a film recommender from scratch on two thousand people's viewing histories and evaluate it properly:

- a **split by time** that holds out each user's latest film, keeping validation and test apart;
- **ranking metrics** over the whole catalogue, recall@k and NDCG with ties handled honestly, plus the sampled shortcut many papers use;
- two **baselines**: the most popular films, and item-to-item collaborative filtering;
- **EASE**, a linear model with a closed-form solution that holds its own against deep models;
- **implicit ALS**, matrix factorisation that treats unwatched films as weak evidence rather than dislikes;
- an **evaluation** that tunes every model on validation films, tests the winners once, and reports coverage, popularity bias and results for light and heavy users. A random split and sampled metrics run alongside to show how much they flatter.

The data is synthetic, because the best-known public datasets come with licence terms that limit how they can be shared and used. It has what makes the real thing hard: a long tail of rarely watched films, a few heavy users and many light ones, favourite genres, and tastes that drift over time.

**Why it impresses.** "How would you evaluate a recommender offline?" is a standard interview question for ML engineers and data scientists, and it's easy to miss the leaks. You'll answer it with numbers you measured: how much a random split flatters, what a sampled metric really measures, and what accuracy alone hides.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what does the recommender do, what data was it evaluated on, and what's the headline result?
:::

:::writeup
id: design
title: Design decisions
words: 80
--- prompt
Explain two or three choices and their trade-offs. Why hold out each user's last film rather than random ones? Why tune on validation films and report on separate test films? Why rank against the whole catalogue instead of 100 sampled films? Why report coverage and results for light and heavy users, not just accuracy?
:::

:::writeup
id: results
title: What the evaluation shows
words: 60
--- prompt
Interpret `results/recommender.png` and your report. Which model won, and by how much over popularity? How much did the random split flatter each model, and what did the sampled metric really measure? Who gains most from personalisation, light users or heavy ones? Does the example user's list make sense?
:::

:::writeup
id: next
title: What I'd do next
words: 30
--- prompt
What would most improve it? For example: use what's known about films so that new ones can be recommended, try a two-tower model, measure novelty and diversity, or test the winner on real users with an A/B test or interleaving.
:::
