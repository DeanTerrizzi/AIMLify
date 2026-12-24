---
id: should-you-phd
title: Should You Do a PhD?
summary: An honest look at the doctorate in machine learning. What a PhD trains you for, how it differs between the US, the UK and continental Europe, when it matters for a career and when it doesn't, stipends and fellowships, the financial trade-off as a net present value, the day-to-day experience and wellbeing, alternatives, and how to apply.
minutes: 26
xp: 120
tags: phd, careers, graduate school, decision making, funding
added: 0.5.0
---

A PhD is several years of your life, usually at a fraction of what you could earn elsewhere, spent on problems nobody knows how to solve. For the right person at the right time it's the best training there is for a research career. For others it's an expensive detour. This lesson is meant to help you tell which you are.

## What a PhD is for

A PhD trains you to do **original research independently**. By the end you should be able to find a problem worth solving, solve it, and convince experts that you have, without anyone telling you what to do next. The thesis must make an original contribution to knowledge, and the examiners judge whether it does.

That's a different goal from a taught degree. You learn by doing research under supervision, and most of what you learn is unwritten: how to choose problems, how to tell a real result from noise, how to write and present, and how to keep going when most of what you try fails.

## Three shapes of PhD

**United States.** Usually five or six years, often entered straight after a bachelor's degree. The first year or two include coursework and a qualifying exam. Students are funded as research or teaching assistants or by fellowships, with tuition covered. You're typically admitted to a department and settle on an advisor during the first year.

**United Kingdom.** Usually three to four years, often after a master's, with little or no coursework. Funding is commonly tied to a project, a supervisor or a **Centre for Doctoral Training** (CDT), which adds a taught first year and usually lasts four years. You apply to a supervisor or programme rather than to a department.

**Continental Europe.** Often three to five years, frequently as a salaried employee with a contract and pension contributions, as in Germany, the Netherlands, Switzerland and the Nordic countries. You apply for an advertised position much as you would for a job.

**Industrial and part-time PhDs** also exist. They're co-supervised with a company or done alongside a job, and they trade some freedom for funding and practical problems.

## When it matters

A PhD matters most for **research scientist** roles in which you're expected to lead a research agenda, and it's essential for an **academic career**. It matters much less for machine learning engineering, AI engineering, infrastructure and product roles, and many **research engineers** at leading labs don't have one. Degrees, PhDs and Other Ways In covers these trade-offs from the hiring side.

What hiring managers actually value is evidence of research ability: papers, open research code, and the ability to discuss research deeply. A PhD is the most common way to build that evidence, not the only one.

## Money

**Stipends** are modest and vary widely:

- In the UK, the UKRI minimum stipend for 2026–27 is £21,805 a year, or £23,805 in London. It's tax-free, and tuition fees of £5,238 are paid on top.
- In the US, stipends at well-funded computer science departments are higher in dollars, but so is the cost of living nearby. MIT's twelve-month rate for doctoral research assistants in 2025–26 was \$4,269 a month, about \$51,000 a year. Many departments pay considerably less.
- Fellowships add prestige and freedom. The NSF Graduate Research Fellowship pays a \$37,000 stipend for each of three years, plus \$16,000 a year to the university. It made about 2,500 awards in 2026, and its eligible fields were narrowed at short notice in 2025, so check the current rules. Companies such as Google and NVIDIA also run PhD fellowships.

The bigger financial factor is **opportunity cost**: the salary you don't earn. Comparing streams of money that arrive at different times needs a **discount rate** $r$, which captures that money now is worth more than money later. The **net present value** of yearly cash flows $c_0, c_1, \dots$ is

$$\mathrm{NPV} = \sum_{t \ge 0} \frac{c_t}{(1 + r)^t}$$

In the exercise you'll compare an industry path with a PhD path using illustrative numbers. With a £50,000 starting salary growing 4% a year, a four-year PhD on the UKRI stipend, a 30-year horizon and a 3% discount rate, the PhD graduate needs to earn about 26% more than the industry path's starting salary for the two to break even. A five-year PhD needs about 34%. Research scientist roles can pay that premium and more, but many PhD graduates take jobs that don't. The honest conclusion is that a PhD is rarely a good financial investment on its own, and people who do one for the right reasons mostly aren't doing it for the money.

## The experience

A PhD is unusually unstructured. You have great freedom and little external feedback, most ideas fail, results arrive in bursts after long droughts, and comparing yourself with the most visible people in your field is almost guaranteed to make you feel behind. Feeling like an impostor is close to universal.

Mental health deserves attention. A widely cited survey (Evans and others, 2018) found graduate students reporting anxiety and depression at more than six times the rate of the general population, though its respondents weren't a random sample. What helps: a regular routine, peers to talk to, exercise and sleep, separating your self-worth from your results, and using university support services early rather than late. The relationship with your advisor matters more to your experience than almost anything else, which is why the next lesson is about choosing one.

## Alternatives

- **Research engineer** roles, where strong engineers do research-adjacent work and sometimes move into research.
- **Residency and fellowship programmes** at some companies and labs, which give people without PhDs a year or two of research experience.
- **Research assistant** posts at universities or institutes, a good way to test research before committing.
- **A master's with a research thesis**, which gives a taste of research in one or two years.
- **Open research communities** and independent projects that produce real papers.
- **Doing a PhD later.** Many people start after a few years in industry, with clearer goals and better engineering skills.

## Deciding

- **Try research first**: an undergraduate project, a summer research internship or a research assistant job. If you don't enjoy open-ended problems for months at a time, a PhD will be hard going.
- **Talk to current students and recent graduates**, not only to professors. Ask what a bad week looks like.
- **Write down what you want** from the next five years and score the options against it. A **weighted decision matrix** makes your priorities explicit: rate each option on each criterion, weight the criteria by importance, and compare the totals. Its main value is often that you disagree with the answer, which tells you what you really care about.
- **Consider regret**: which choice would you regret more at 40?

## Applying

In the **US**, applications are due around December for an autumn start. They include a statement of purpose, transcripts and usually three recommendation letters. The letters matter most, especially from researchers who've seen you do research. Research experience counts for far more than grades beyond a threshold, and many computer science departments no longer require the GRE.

In the **UK and Europe**, you usually apply for a specific project, supervisor or doctoral training centre, often with a research proposal, and contacting potential supervisors beforehand is normal and expected. Deadlines vary but often fall in winter for an autumn start.

Everywhere, a focused statement beats a general one. Name the problems you want to work on, why, and which people you'd like to work with, and show evidence that you can do research.

:::exercise
id: phd-decision
title: Weigh the PhD decision
--- prompt
All numbers in this exercise are illustrative. Implement:

- `npv(cashflows, rate)`: the net present value of yearly cash flows, the first at $t = 0$.
- `industry_path(salary, growth, years)`: yearly incomes starting at `salary` and growing by the fraction `growth` each year, for `years` years.
- `phd_path(stipend, phd_years, salary, growth, years, premium=0.0)`: the stipend for the first `phd_years` years, then a salary starting at `salary * (1 + premium)` and growing by `growth` each year, for `years` years in total.
- `breakeven_premium(stipend, phd_years, salary, growth, years, rate)`: the premium at which both paths have the same NPV. The PhD path's NPV is linear in `1 + premium`, so you can solve for it directly.
- `weighted_scores(options, weights)`: `options` maps each option to a dict of scores by criterion; `weights` maps each criterion to a positive weight. Normalise the weights to sum to 1 and return a dict of each option's weighted score.
- `best_option(options, weights)`: the option with the highest weighted score, breaking ties alphabetically.
--- starter
def npv(cashflows, rate):
    return sum(cashflows)

def industry_path(salary, growth, years):
    return [salary] * years

def phd_path(stipend, phd_years, salary, growth, years, premium=0.0):
    return [stipend] * phd_years + [salary] * (years - phd_years)

def breakeven_premium(stipend, phd_years, salary, growth, years, rate):
    return 0.0

def weighted_scores(options, weights):
    return {name: sum(scores.values()) for name, scores in options.items()}

def best_option(options, weights):
    return sorted(options)[0]
--- solution
def npv(cashflows, rate):
    return sum(c / (1 + rate) ** t for t, c in enumerate(cashflows))

def industry_path(salary, growth, years):
    return [salary * (1 + growth) ** t for t in range(years)]

def phd_path(stipend, phd_years, salary, growth, years, premium=0.0):
    return [stipend if t < phd_years else salary * (1 + premium) * (1 + growth) ** (t - phd_years)
            for t in range(years)]

def breakeven_premium(stipend, phd_years, salary, growth, years, rate):
    target = npv(industry_path(salary, growth, years), rate)
    during = npv(phd_path(stipend, phd_years, 0.0, growth, years), rate)
    after = npv(phd_path(0.0, phd_years, salary, growth, years), rate)
    return (target - during) / after - 1

def weighted_scores(options, weights):
    total = sum(weights.values())
    return {name: sum(scores[c] * w / total for c, w in weights.items()) for name, scores in options.items()}

def best_option(options, weights):
    scores = weighted_scores(options, weights)
    return max(sorted(scores), key=lambda name: scores[name])
--- tests
assert abs(npv([100, 100], 0.1) - 190.909) < 1e-3 and abs(npv([-100, 110], 0.1)) < 1e-9, "110 next year is worth 100 today at 10%"
ind = industry_path(50000, 0.04, 30)
assert len(ind) == 30 and ind[0] == 50000 and abs(ind[2] - 54080) < 1e-6, "Grow 4% a year from £50,000"
phd = phd_path(21805, 4, 50000, 0.04, 30)
assert phd[:4] == [21805] * 4 and phd[4] == 50000 and abs(phd[5] - 52000) < 1e-6 and len(phd) == 30, "Four years on the stipend, then the same salary path, delayed"
assert npv(phd, 0.03) < npv(ind, 0.03), "With no premium, the PhD path is worth less"
b = breakeven_premium(21805, 4, 50000, 0.04, 30, 0.03)
assert abs(b - 0.2613) < 1e-3, f"About a 26% salary premium to break even, got {b:.3f}"
assert abs(npv(phd_path(21805, 4, 50000, 0.04, 30, b), 0.03) - npv(ind, 0.03)) < 1e-3, "At the break-even premium, the NPVs match"
assert breakeven_premium(21805, 5, 50000, 0.04, 30, 0.03) > b, "A longer PhD needs a bigger premium"
assert breakeven_premium(21805, 4, 50000, 0.04, 30, 0.06) > b > breakeven_premium(21805, 4, 50000, 0.04, 30, 0.0), "The more you discount the future, the bigger the premium needed"
assert breakeven_premium(37000, 5, 50000, 0.04, 30, 0.03) < breakeven_premium(21805, 5, 50000, 0.04, 30, 0.03), "A higher stipend lowers the bar"
options = {"PhD": {"research": 9, "income": 3, "learning": 9, "stability": 5},
           "Industry": {"research": 5, "income": 9, "learning": 6, "stability": 7},
           "Research engineer": {"research": 7, "income": 8, "learning": 7, "stability": 6}}
s = weighted_scores(options, {"research": 3, "income": 1, "learning": 2, "stability": 1})
assert abs(s["PhD"] - 53 / 7) < 1e-9, "Weights 3, 1, 2, 1 normalise to sevenths: (27 + 3 + 18 + 5) / 7"
assert best_option(options, {"research": 3, "income": 1, "learning": 2, "stability": 1}) == "PhD", "Weight research and learning, and the PhD wins"
assert best_option(options, {"research": 1, "income": 3, "learning": 1, "stability": 2}) == "Industry", "Weight income and stability, and industry wins"
assert best_option(options, {"research": 1, "income": 1, "learning": 1, "stability": 1}) == "Research engineer", "Weight everything equally, and the middle path wins"
assert best_option({"A": {"x": 1}, "B": {"x": 1}}, {"x": 1}) == "A", "Ties go alphabetically"
--- hint
Split the PhD path's NPV into the stipend years (computed with salary 0) and the salary years (computed with stipend 0). The salary part scales with 1 + premium, so 1 + premium = (industry NPV − stipend NPV) / salary-part NPV.
:::

:::quiz
Q: What is a PhD primarily meant to train?
+ The ability to do original research independently
- Advanced coursework in a field
- Teaching skills
E: The thesis must make an original contribution, and the training is in finding and solving open problems.

Q: Which roles most often expect a PhD?
+ Research scientists and academics
- Machine learning engineers who deploy models
- Product managers who work on AI features
E: Research scientists who lead a research agenda usually need one, as do academic posts. Engineering roles, including many research engineering ones, generally don't require one.

Q: At a 10% discount rate, what is £110 received in one year worth today, in pounds?
= 100 ~ 0.5
E: 110 / 1.1 = 100.

Q: In the lesson's illustrative model, why does a higher discount rate raise the break-even premium?
+ The PhD's costs come first, and its gains come later
- A higher discount rate lowers the stipend that the university pays
- The PhD lasts longer
E: The income gap is largest in the stipend years, at the start. Discounting shrinks the later years, in which the premium is earned.

Q: What's often the most useful outcome of a weighted decision matrix?
+ Finding out that you disagree with its answer
- A precise prediction of the career that would suit you best
- A way to decide without having to talk to other people
E: That shows what you really care about. The matrix makes your priorities explicit, so you can test them.
:::
