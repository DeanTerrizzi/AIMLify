---
id: offers-negotiation
title: Offers and Negotiation
summary: Reading, comparing and negotiating job offers. Levels, base pay, bonuses and sign-on bonuses; how equity vests at public companies; what startup options are really worth after preferences and dilution; pay transparency laws; and how to negotiate well and honestly.
minutes: 26
xp: 95
tags: offers, negotiation, compensation, equity, careers
added: 0.5.0
---

An offer is a package, not a number, and two offers with the same headline figure can be worth very different amounts. A little arithmetic and a calm conversation can change what you earn for years, because next year's raise, bonus and new equity are usually percentages of what you agree now.

## What's in an offer

- **Level and title.** Often the most important line. The level sets your pay band, your scope and how far you are from promotion, so one level higher can be worth more than any bonus.
- **Base salary.** The most certain part.
- **Bonus.** A target percentage of base, scaled by how the company and you perform. Ask how often it actually pays out in full.
- **Equity.** Shares or options, granted now and vesting over several years.
- **Sign-on bonus.** A one-off payment, often to make up for a bonus or unvested equity you're leaving behind. You usually have to pay it back if you leave within a year or two.
- **Benefits.** Pension or 401(k) contributions, health insurance, leave, a learning budget, equipment.
- **Terms.** Start date, location and remote policy, visa sponsorship, notice period, and the contract's clauses on intellectual property, side projects and non-competes. Read them before you sign.

## Equity at public companies

Public companies usually grant **restricted stock units (RSUs)**: a promise of shares that become yours as they vest. A common schedule runs for four years with a one-year **cliff**: nothing is yours until your first anniversary, when 25% vests at once, and the rest then vests monthly or quarterly. Some companies load the later years instead. Amazon's grants have been reported to vest 5%, 15%, 40% and 40% over four years, with larger sign-on bonuses in the first two years to even out pay.

Three things to check:

- **The grant is fixed in shares**, so its value moves with the share price. "\$400,000 over four years" is a value on the day of the grant, not a promise.
- **Refreshers.** Many companies add a new grant every year. Without them, pay drops sharply in year five, when the first grant has fully vested. Ask what typical refreshers are at your level.
- **Year-one pay can mislead.** Compare offers over the whole vesting period, not just the first year.

## Startup equity

Startups usually grant **stock options**: the right to buy shares later at a fixed **strike price**. They're worth something only if the company is sold or goes public at a high enough price, and several things stand between the headline figure and your payout:

- **Preferences.** Investors usually hold preferred shares, which get their money back first in a sale (a **liquidation preference**). In a modest sale, holders of common shares, including employees, can get little or nothing.
- **Dilution.** Each funding round issues new shares, so your percentage of the company shrinks.
- **Probability.** Most startups never reach a large exit.
- **Cost of exercising.** Buying the shares costs the strike price for each option, can trigger tax, and in the US usually has to happen within about 90 days of leaving, unless the company offers a longer window.

Ask for the numbers you need to do the sums: the total number of shares (fully diluted), your strike price, the latest valuation and price per preferred share, and the total liquidation preference. Then, for each exit scenario:

$$
\text{per share} = \frac{\text{exit value} - \text{preferences}}{\text{shares at exit}}
$$

$$
\text{payout} = \text{options} \times \max(0,\ \text{per share} - \text{strike})
$$

Weight each scenario by your estimate of its probability, and treat the result as a lottery ticket. It is usually far below the paper value a recruiter quotes, which typically multiplies your options by the latest preferred price and ignores preferences, dilution and failure.

## Know the market

- **Data.** Levels.fyi collects self-reported offers by company and level. Ask friends at similar companies, and ask recruiters for the band: many will share it.
- **Pay transparency laws.** More than a dozen US states, starting with Colorado in 2021 and including California, Washington and New York, require pay ranges in job adverts. The EU's Pay Transparency Directive of 2023 gives applicants the right to know the starting pay, or its range, before the interview, and bans employers from asking about your pay history. Member states had to write it into national law by 7 June 2026, but many were late, so check your own country's rules.

## Negotiating

Most offers have room to move, and recruiters expect a polite negotiation. Done well, it rarely costs anyone an offer.

- **Be enthusiastic and specific.** "I'm excited about this team. I have another offer with a higher total; is there flexibility on the equity?" works far better than a vague "Can you do better?".
- **Know your alternative.** Your best alternative to a negotiated agreement, or **BATNA** (a term from Fisher and Ury's *Getting to Yes*, 1981), is what you'll do if this falls through: another offer, or staying where you are. A real competing offer is the strongest lever there is. Never invent one.
- **Anchors work both ways.** The first number named tends to pull the final result towards it (Galinsky and Mussweiler 2001). If you're asked for your expectations early, either give a well-researched range from the top of the market, or ask for the company's range first.
- **Negotiate the package.** Base pay is often fixed by the band. The level, equity, sign-on bonus, start date and remote terms often have more room.
- **Ask once, clearly, with reasons**, then let them come back to you. Don't accept on the call: ask for the offer in writing and take a day.
- **Deadlines.** Offers that expire within days are common at startups. Asking for a week or two more is reasonable. Tell the other companies about your deadline, as they can often speed up.
- **Once you accept, stop looking.** Backing out of an accepted offer damages trust in a small field.

Outcomes don't depend only on individual skill. A study of Australian workplace data (Artz, Goodall and Oswald 2018) found that women asked for pay rises as often as men but were less likely to get them. That's one reason pay transparency laws exist, and a reason to compare offers on data rather than on how hard someone pushed.

## Comparing offers

Put every offer on the same footing:

1. **List pay year by year** over the vesting period: base pay with expected raises, the bonus at target, the equity vesting that year (refreshers included), and any sign-on bonus.
2. **Discount later years a little.** Money now is worth more than money later, and future equity is uncertain.
3. **Value startup equity separately**, scenario by scenario, and decide how much of that lottery ticket you're willing to count.
4. **Weigh what the numbers miss**: the team, the manager, what you'll learn, the commute, visa security. The best-paid offer isn't always the best offer.

:::exercise
id: offer-compare
title: Compare three offers
--- prompt
An offer is a dictionary like this:

```python
offer = {
    'base': 160000,
    'raise': 0.03,
    'bonus': 0.15,
    'grant': 400000,
    'schedule': [0.25] * 4,
    'refresh': 80000,
    'sign_on': [30000, 0],
}
```

Here `base` is the first year's base pay and `raise` the yearly raise after that; `bonus` is the target bonus as a fraction of that year's base; `grant` is the initial equity grant, valued at the grant date; `schedule` gives the fraction of any grant that vests in each year; `refresh` is the value of a new grant made every year from year 2; and `sign_on` lists the sign-on bonus paid in years 1, 2 and so on. Write:

1. `yearly_comp(offer, years=4)`: total pay in each year `t = 1, ..., years`, as a list. Base pay in year `t` is `base × (1 + raise)^(t − 1)`; the bonus is that year's base times `bonus`. Equity in year `t` is `grant × schedule[t − 1]` (zero once the schedule has run out), plus, for every refresher granted at the start of a year `r` from 2 to `t`, `refresh × schedule[t − r]` (again zero past the end of the schedule). Add the sign-on bonus for year `t` if the list is long enough.
2. `npv(values, rate)`: the present value of yearly amounts paid at the end of years 1, 2, ..., discounted at `rate`.
3. `option_value(n_options, strike, shares_now, dilution, scenarios, preference=0.0)`: the expected payout from startup options. Shares at exit are `shares_now × (1 + dilution)`. `scenarios` is a list of `(probability, exit_value)` pairs; any remaining probability is an exit worth nothing. Each scenario pays `n_options × max(0, (exit_value − preference) / shares − strike)`.
4. `rank_offers(offers, years=4, rate=0.05)`: `offers` maps names to offers. Each offer's value is the NPV of `yearly_comp`, plus, if it has an `'equity_value'` key, that amount discounted from the final year. Return `(name, value rounded to a whole number)` pairs, highest value first.
--- starter
def yearly_comp(offer, years=4):
    # Placeholder: ignores raises, refreshers and the vesting schedule
    year_one = offer['base'] * (1 + offer['bonus']) + offer['grant'] / 4
    return [year_one] * years

def npv(values, rate):
    return float(sum(values))

def option_value(n_options, strike, shares_now, dilution, scenarios, preference=0.0):
    # Placeholder: the "paper value" at a share price of 10
    return n_options * (10 - strike)

def rank_offers(offers, years=4, rate=0.05):
    return [(name, 0) for name in offers]
--- solution
def yearly_comp(offer, years=4):
    schedule = offer['schedule']
    vest = lambda k: schedule[k] if 0 <= k < len(schedule) else 0.0
    sign_on = offer.get('sign_on', [])
    out = []
    for t in range(1, years + 1):
        base = offer['base'] * (1 + offer.get('raise', 0.0)) ** (t - 1)
        bonus = base * offer.get('bonus', 0.0)
        equity = offer.get('grant', 0.0) * vest(t - 1)
        for r in range(2, t + 1):
            equity += offer.get('refresh', 0.0) * vest(t - r)
        extra = sign_on[t - 1] if t <= len(sign_on) else 0.0
        out.append(base + bonus + equity + extra)
    return out

def npv(values, rate):
    return sum(v / (1 + rate) ** t for t, v in enumerate(values, start=1))

def option_value(n_options, strike, shares_now, dilution, scenarios, preference=0.0):
    shares = shares_now * (1 + dilution)
    return sum(p * n_options * max(0.0, (exit_value - preference) / shares - strike) for p, exit_value in scenarios)

def rank_offers(offers, years=4, rate=0.05):
    scored = []
    for name, offer in offers.items():
        value = npv(yearly_comp(offer, years), rate)
        value += offer.get('equity_value', 0.0) / (1 + rate) ** years
        scored.append((name, round(value)))
    return sorted(scored, key=lambda item: -item[1])
--- tests
A = {'base': 160000, 'raise': 0.03, 'bonus': 0.15, 'grant': 400000, 'schedule': [0.25] * 4, 'refresh': 80000, 'sign_on': [0, 0]}
B = {'base': 150000, 'raise': 0.03, 'bonus': 0.0, 'grant': 400000, 'schedule': [0.05, 0.15, 0.4, 0.4], 'refresh': 0, 'sign_on': [75000, 60000]}
C = {'base': 140000, 'raise': 0.03, 'bonus': 0.0, 'grant': 0, 'schedule': [0.25] * 4, 'refresh': 0, 'sign_on': []}
close = lambda a, b: all(abs(x - y) < 1e-6 * max(1, abs(y)) for x, y in zip(a, b)) and len(a) == len(b)
assert close(yearly_comp(A), [284000, 309520, 335205.6, 361061.768]), "Offer A: base with raises, a 15% bonus, the initial grant at 25% a year and one more refresher each year"
assert close(yearly_comp(B), [245000, 274500, 319135, 323909.05]), "Offer B: back-loaded vesting (5/15/40/40) with sign-on bonuses in the first two years"
assert close(yearly_comp(C), [140000, 144200, 148526, 152981.78]), "Offer C: base pay only"
six = yearly_comp(A, 6)
assert abs(six[4] - 287093.616) < 0.01 and six[4] < six[3], "In year 5 the initial grant has fully vested, so pay drops even with refreshers"
assert abs(npv([100, 100], 0.1) - 173.553719) < 1e-5, "100 at the end of each of two years, at 10%, is worth about 173.55 now"
ov = option_value(40000, 2.0, 20e6, 0.5, [(0.1, 1e9), (0.2, 1e8)], preference=5e7)
assert abs(ov - 118666.6667) < 0.01, "A 10% chance of a 1-billion exit pays out; the 100-million exit leaves nothing above the strike once preferences and dilution are counted"
assert option_value(40000, 2.0, 20e6, 0.5, [(1.0, 4e7)], preference=5e7) == 0, "An exit below the preferences pays common shareholders nothing"
ranked = rank_offers({'A': A, 'B': B, 'C': {**C, 'equity_value': ov}})
assert [name for name, _ in ranked] == ['A', 'B', 'C'], "With the expected option value, the startup offer comes last"
assert abs(dict(ranked)['A'] - 1137830) <= 1 and isinstance(dict(ranked)['A'], int), "Round each value to a whole number"
assert [name for name, _ in rank_offers({'A': A, 'B': B, 'C': {**C, 'equity_value': 1e6}})][0] == 'C', "If you believed the options were worth 1 million, the startup would come first"
assert abs(option_value(1000, 1.0, 1e6, 0.0, [(0.5, 3e6), (0.25, 5e6)]) - 2000) < 1e-9, "Add up every scenario: 0.5 × 1,000 × (3 - 1) + 0.25 × 1,000 × (5 - 1)"
assert rank_offers({'C': {**C, 'equity_value': 1e6}}) == [('C', 1340990)], "Pay is worth 518,288 now, and 1 million at the end of year 4 is worth 1,000,000 / 1.05^4 = 822,702"
assert rank_offers({'C': {**C, 'equity_value': 5e5}}, years=2, rate=0.1) == [('C', 659669)], "Use the years and the rate you're given"
--- hint
In `yearly_comp`, the refresher granted at the start of year `r` is in its `(t − r + 1)`-th year of vesting during year `t`, so it contributes `refresh × schedule[t − r]`. A small helper `vest(k)` that returns 0 when `k` is outside the schedule keeps the code tidy.
:::

:::quiz
Q: Offer A pays more in year one, but offer B pays more over four years. What usually explains this?
+ Different vesting schedules and sign-on bonuses, which is why you should compare the whole vesting period
- One of the offers contains a mistake
- Year-one pay always predicts the total, so this can't happen
E: Back-loaded vesting and front-loaded sign-on bonuses shift money between years.

Q: A recruiter says your 40,000 options are "worth \$320,000", using the last round's price of \$10 a share and your \$2 strike. What does this figure leave out? (Select all that apply.)
+ Investors' liquidation preferences, which are paid first in a sale
+ Dilution from future funding rounds
+ The chance that the company never has a large exit
- The strike price
E: The figure does subtract the strike (\$10 − \$2 = \$8 per option), but it uses the preferred price and ignores preferences, dilution and failure.

Q: What is a BATNA?
+ Your best alternative if this negotiation fails
- The most the company can pay for the role, which a good negotiator tries to find out
- A kind of stock option
E: It might be another offer or your current job. The term comes from Fisher and Ury's *Getting to Yes*. Your BATNA decides how firmly you can negotiate.

Q: Base pay is fixed by the salary band. Which parts of an offer often have more room? (Select all that apply.)
+ The level
+ The equity grant
+ The sign-on bonus
- The pension rules that apply to all staff
E: Company-wide benefits rarely change for one person; individual terms often can.

Q: You'll be paid 100 at the end of each of the next two years. At a discount rate of 10% a year, what is that worth today?
= 173.55 ~ 0.1
E: $100/1.1 + 100/1.21 \approx 90.91 + 82.64 = 173.55$.
:::
