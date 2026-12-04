# Case study: summaries for supplier vetting

**In short:** the summary's job is to help an analyst decide in under a minute whether a company deserves a closer
look. So it opens with the red flags, or says plainly there are none, and then gives a short snapshot. I built three
versions and compared them:

- **v1** lets the model read the raw record and decide what counts as a red flag.
- **v2** has Python compute the facts and apply explicit red-flag rules, and the model only writes them up.
- **v3** is v2 with the fixes its evaluation pointed to, plus one round of automatic check-and-repair.

I recommend **v3** ([`summaries/v3-checked.jsonl`](summaries/v3-checked.jsonl)). It and the other versions are in
[`summaries/`](summaries/), so they can be compared side by side in the viewer.

All 50 companies were summarised and checked automatically. An LLM judge read every record, and I hand-checked what
it flagged. The last step, hand labels from the point of view of the vetting team, is built but not done. Section 3
says what that leaves unproven.

## 1. What a good summary is for this team, and why

### The decision the summary serves

The team reads a long record (profile, people, three years of financials, court cases) to decide whether a company
is worth a closer look before they use it as a supplier or partner. The summary comes first and the full record
comes after, so the summary doesn't have to be complete. It has to get the first decision right quickly.

The two ways it can fail cost different amounts:

- **A missed red flag** is the expensive failure. If the summary hides a winding-up petition, the analyst may move on
  and the team ends up depending on a company that's being wound up.
- **A false alarm** is cheaper, but it isn't free. Each one costs the analyst a full read, and if the red-flags line
  is often noise, analysts learn to skip it, and then it fails on the company that matters.

### What "good" means, in order of importance

1. **It leads with the red flags, or says there are none.** The first line answers "should I look closer, and why?"
   "None found in the record" is a claim too, and it has to be earned.
2. **Every red flag is there, and nothing that isn't one.** Cases the company *brought* as plaintiff aren't a red
   flag. Nor is a director who holds no shares, or a negative "debt-to-equity" that only means there's no debt.
3. **Every number, date and name is right.** A wrong number is worse than a missing one, because the analyst will
   trust it. Ownership is easy to garble: the record names people by role ("Director 5"), and the same person
   appears in both the directors' and the shareholders' lists.
4. **It's short and the same shape every time:** 80 to 120 words, with the bullets always in the same order, so the
   analyst's eyes go to the same place on every company.
5. **It says what's missing.** No accounts, only one year of them, or the latest accounts being 21 months old all
   matter, because the analyst can't see a gap that isn't pointed out.

It also **never recommends approving or rejecting** a company. That call belongs to the analyst, who knows things
the record doesn't.

### The format

```
**Red flags:** <every red flag, most severe first, each with its key number or date>
               (or exactly: None found in the record.)

- **Business:** what it does, where, how old it is, its status
- **Finances:** size, trend, profitability, balance sheet, naming the financial year
- **People:** who controls it, recent changes in directors or owners
- **Litigation:** cases against the company versus cases it brought
- **Gaps:** what the record doesn't tell you (left out if nothing is missing)
```

Here is the same company in v1 and v3. v1 reports operating cash flow 1,000 times too high (the record says
RM 523,695) and adds an apologetic note about it. It also promotes a quick ratio of 0.96 to a red flag:

> **v1:** **Red flags:** Disclaimer of audit opinion for FY2023; quick ratio dropped below 1.0 to 0.96 in FY2024;
> negative net working capital of -RM 87.4k in FY2024. … positive operating cash flow of RM 523.7m (note: analyst
> record reports cash flow in RM, not millions) …

> **v3:** **Red flags:** Auditor Audit Firm 3 gave a disclaimer of opinion on FY2023 accounts; liabilities were 2.6x
> equity in FY2024 at RM 4.6m versus RM 1.7m.
>
> - **Business:** Operates private kindergartens and nurseries (tadika swasta dan taska) in Johor Bahru, registered
>   in Selangor. Active 34-year-old private limited company incorporated on 7 Dec 1991 with RM 2.5m share capital.
> - **Finances:** In FY2024, revenue grew 37% to RM 5.6m, with profit after tax of RM 386k, operating cash flow of
>   RM 524k, cash of RM 709k, and borrowings of RM 2.7m.
> - **People:** Controlled by Director 1 (Managing Director, 51.02% shareholder) and Director 2 (Director, 48.98%
>   shareholder). No recent director or owner changes.
> - **Litigation:** None on record.

### What counts as a red flag

I wrote this down as explicit rules ([`summariser/facts.py`](summariser/facts.py)) rather than leaving it to the
model each time. That makes the definition something the team can read, argue with and change.

| Severity | Red flag | Rule |
|---|---|---|
| High | Not active | Status is anything but Active (e.g. winding up) |
| High | Winding-up petition | Pending, or judgment entered |
| High | Audit | Disclaimer of opinion, or a going-concern uncertainty |
| High | Insolvent balance sheet | Negative equity, or liabilities above 5x equity |
| Medium | Litigation against it | Cases as defendant, with the pending claims as a share of equity |
| Medium | Past winding-up petition | Settled, withdrawn or dismissed |
| Medium | Leverage | Liabilities above 2x equity |
| Medium | Losses | A net loss together with negative operating cash flow |
| Medium | Debt service | Debt-service cover below 1.0 or interest cover below 1.5 (only when profitable) |
| Medium | Liquidity | Quick ratio below 0.8 |
| Medium | Decline | Revenue down more than 20% over the years on record |
| Medium | No financials | No accounts on record |
| Medium | Control change | The largest shareholder became a director in the last 12 months |
| Medium | Other audit opinions | Qualified or adverse |
| Context only | | A recent return to profit, a short trading history, accounts more than 7 months old, a name change in the last 2 years, board turnover, a corporate parent, cases only as plaintiff |

The "context only" items go in the bullets but not the red-flags line. The thresholds are my judgement, not the
team's, and they're the first thing I'd check with the team (see section 4). 34 of the 50 companies have at least one
red flag under these rules, and 8 have a high-severity one.

## 2. What I built

```mermaid
flowchart LR
    D[data/companies.jsonl] --> F[facts.py<br/>rules compute facts<br/>and red flags]
    F --> S[Fact sheet]
    S --> W[LLM writes<br/>the summary]
    W --> C[checks.py<br/>automatic checks]
    C -- problems found --> R[LLM repairs<br/>once]
    C -- clean --> O[summaries/v3-checked.jsonl]
    R --> O
    O --> E[Evaluation:<br/>checks, LLM judge,<br/>reader test, hand labels]
```

### Three versions, one idea taken further each time

| Version | What the model reads | Who decides the red flags | Extra |
|---|---|---|---|
| `v1-baseline` | The raw record as JSON | The model | |
| `v2-facts-first` | A fact sheet computed by Python | The rules in `facts.py` | |
| `v3-checked` | The same fact sheet, with clearer ownership and location facts | The rules | Names copied exactly, then one check-and-repair round |

v1 and v2 use the same output instructions word for word, so the comparison between them is about the design, not
the prompt wording.

**Why facts-first.** LLMs write well, but they're unreliable at arithmetic, at applying a threshold the same way 50
times, and at reading dates (v1 often reported a case's filing date as the date it was settled). Python is good at
exactly those things. In v2 the model never computes anything: the fact sheet gives it the numbers already rounded,
and the red flags already decided and ranked. Its only job is to write them up clearly in the right shape.

**Why check-and-repair.** The automatic checks in section 3 cost nothing to run, so v3 runs them on every draft. If
they find a problem (an unmatched number, a wrong name or stake, a missed red flag, over the word limit, wrong shape),
the draft goes back to the model once, with the specific problems listed. Drafts are kept in
`summaries/v3-checked-draft.jsonl`, so the effect of the repair can be measured.

### Model and provider

- **Provider:** Google Gemini's free tier, through its OpenAI-compatible endpoint, at temperature 0.2 for writing and
  0 for judging.
- **Writer:** `gemini-3.5-flash-lite`. I started with `gemini-3.6-flash`, but its free tier allows 20 requests a day,
  which ran out on the first full run.
- **Judge:** the same model. The larger free models were either out of quota or overloaded (503 errors). It's a real
  weakness that the judge and the writer are the same model, and section 3 deals with it.
- **Saved responses:** every response is saved in `runs/cache/` (about 450 calls in all), keyed by a hash of the
  request. That means every summary and score in this document can be rebuilt offline without calling the model
  again.

### Which companies

All 50 companies were used for generation, the automatic checks and the LLM judge. For hand labelling I picked 15
(`LABEL_SAMPLE` in [`summariser/data.py`](summariser/data.py)) to cover the cases that test the definition:

- **Clean** companies, to test "None found": SYN-000282, SYN-001085.
- **Plaintiff-only litigation**, where cases look alarming but aren't: SYN-000267, SYN-001970.
- **Winding up or petitions:** SYN-000286, SYN-000545, SYN-001212, SYN-001389.
- **Audit problems:** SYN-000217, SYN-001569.
- **Balance sheet and losses:** SYN-000451, SYN-000546.
- **Ownership quirks and missing data:** SYN-000029 (a new majority-owner director), SYN-000381 and SYN-001203 (two
  different companies with the same holding-company name), SYN-001203 (no financials).

### Code

| Path | What it does |
|---|---|
| `summariser/facts.py` | Rules: facts, red flags and the fact sheet. Run `just facts SYN-000217` to see one. |
| `summariser/prompts.py` | The prompts for each version |
| `summariser/generate.py` | Writes `summaries/<version>.jsonl`, with parallel calls and the repair round |
| `summariser/llm.py` | The API client: response cache, rate limiting, retries |
| `summariser/checks.py` | The automatic checks |
| `summariser/judge.py` | The LLM judge, the reader test, and the check against hand labels |
| `summariser/report.py` | Combines everything into [`eval/REPORT.md`](eval/REPORT.md) |
| `labelling/` | The hand-labelling and blind comparison page |

```bash
just generate v3-checked --offline   # rebuild from saved responses (drop --offline to call the API)
```

```bash
just evaluate v1-baseline v2-facts-first v3-checked
```

## 3. How I know whether it's good

I used four kinds of evidence, each catching things the others miss. The most important point first: the automatic
checks show that v3 does what my definition says, but **only the hand labels can show that my definition is right**,
and those aren't done yet.

### 3.1 Automatic checks (all 50 companies, no model calls)

[`summariser/checks.py`](summariser/checks.py) checks each summary against its record:

- **Numbers:** every RM amount, percentage, ratio and year must match a value in the record, or one derived from it
  (a growth rate, a share of equity, a sum), allowing for rounding.
- **People:** every "Director N" or "Shareholder N" must exist, with the right stake, and nobody who holds shares may
  be described as holding none.
- **Red flags:** each red flag the rules found must appear in the red-flags line, matched by keyword patterns.
- **False alarms:** listing red flags for a company where the rules found none.
- **Traps:** reading a negative debt-to-equity as high debt, inventing a filing gap, or calling cases the company
  brought a red flag.
- **Format and length.**

| | v1 | v2 | v3 draft | v3 |
|---|---:|---:|---:|---:|
| Numbers that match the record | 99.9% | 99.8% | 99.9% | 100% |
| Rule red flags named in the red-flags line | 59% | 100% | 100% | 100% |
| Companies with a rule red flag left out | 21 | 0 | 0 | 0 |
| Red flags listed where the rules found none | 38% | 0% | 0% | 0% |
| Summaries naming a person or stake wrongly | 40% | 34% | 0% | 0% |
| Cases the company brought, called a red flag | 4 | 0 | 0 | 0 |
| Right shape and 80 to 120 words | 56% | 46% | 50% | 86% |

What this shows:

- **The model rarely invents numbers, in any version.** Accuracy on numbers was never the main problem, though v1's
  one miss was 1,000 times off (the example in section 1).
- **The real gain from facts-first is in choosing the red flags.**
  - v1 raised red flags for 38% of the companies the rules found clean.
  - It called cases the company *brought* a red flag four times.
  - It buried SYN-000545's going-concern opinion.
  - It said "None found" for SYN-001472 and SYN-001529, where the rules flag leverage of 3.7x and 2.1x and a quick
    ratio of 0.77.
  - v2 and v3 follow the rules almost exactly.
- **The checks found a bug in my own prompt.** A line saying people are named "Director 1, Shareholder 2 and so on"
  led the model to rename owners: Director 5, who owns 98%, became "Shareholder 2". That happened in 34% of v2
  summaries. v3 copies names exactly, and the rate fell to 0%.
- **The repair round mainly fixes shape and length:** from 50% of drafts to 86%.
- **The checks need checking too.** At first they reported one red flag missing in v2 and v3, for SYN-000511, but the
  summary did have it: "operating profit covers interest only 1.35x". The keyword pattern only looked for "interest
  cover". Worse, the repair round had passed that false problem to the model. I fixed the pattern and regenerated
  that one summary. A pattern match is a cheap stand-in for reading, and this is the kind of mistake it makes.

**Limitation:** the red-flag rows measure the summaries against my own rules, and v2 and v3 are told to follow those
rules, so they partly prove what they assume. They show that the writer follows the policy, not that the policy is
right. The next two kinds of evidence don't use the rules.

### 3.2 LLM judge (reads the raw record, never sees my rules)

For each summary, a model reads the full record and lists:

- factual errors;
- missed issues, rated by importance;
- overstatements;
- scores out of 5 for accuracy, coverage, calibration and clarity;
- its own closer-look call.

| | v1 | v2 | v3 |
|---|---:|---:|---:|
| Accuracy | 4.52 | 4.47 | 4.59 |
| Coverage | 4.18 | 4.00 | 3.92 |
| Calibration | 4.48 | 4.53 | 4.29 |
| Clarity | 4.92 | 4.91 | 4.94 |
| "Factual errors" flagged | 30 | 29 | 27 |

**I checked the judge before trusting it,** going through its flagged errors by hand against the records:

- In v2, about 8 of the 29 were real.
- In v3, 3 of the 27 were real, all about wording around people or cases, none a wrong number. The rest were rounding
  it accepted in the same sentence, misreadings (it said v3 confused revenue with profit when it hadn't), or its own
  date errors.
- It also missed an error I found myself: SYN-001085 says "five directors holding shares" and lists four.
- Its own closer-look call changed on 11 of 47 companies depending on which version's summary it was shown, although
  the record was the same.

So I use the judge as **a list of leads to check by hand, not as a score**. The differences in the table are within
its noise. It was still useful: it found the renaming pattern and v1's filing-date mistakes. Most of v3's "missed
issues" are things my rules leave out on purpose, such as negative working capital, falling profit, and leverage
below my 2x threshold. Those are policy questions for the team, not writing bugs.

### 3.3 Reader test (sees only the summary)

A model reads only the summary and makes the closer-look call. If a summary carries the decision, the call from the
summary should match the call from the full record. In practice the reader said "yes" to almost everything (39 of 50
for v1, 45 of 50 for v2), so it can't tell versions apart. I report it but give it no weight. It needs calibrating
against hand labels.

### 3.4 Hand labels (the ground truth, not yet collected)

I built a labelling page ([`labelling/index.html`](labelling/index.html)):

- **The record comes first.** The analyst reads it before seeing any summary, so the label isn't anchored on one.
  They record:
  - their closer-look call (yes, no or unsure);
  - which issues drove it;
  - what a summary must tell them, and what it must not say;
  - how long the record took to read.
- **Blind comparison:** v1 against v3 side by side, labelled A and B in a random order (fixed in
  `eval/blind_order.json`, with 8 pairs one way round and 7 the other).

`report.py` already turns the labels into three measures:

- how often "any red flag" agrees with the analyst's call, and which issues the rules miss;
- how many of the analyst's must-mention points each version covers;
- how often the judge agrees with the analyst, which tells me whether its scores mean anything.

**I didn't collect the labels before the deadline.** So the honest status is: v3 follows my definition far more
closely than v1, with almost no factual errors, but **I haven't yet shown that my definition matches a vetting
analyst's judgement.**

### Known problems in v3

I found these by reading the summaries, not from any metric:

- **Length:** 7 of 50 summaries are 121 to 143 words, mostly companies with several red flags. Should the limit be
  hard, or should it grow with the number of red flags? That's an open question.
- **Clumsy litigation wording:**
  - "Sued 1 time since 2025" (SYN-000640).
  - "2 earlier winding-up petitions filed Jul 2023 and Nov 2025" (SYN-001389). November 2025 isn't earlier.
- **Ownership counts:** "Controlled by 5 directors" when two hold shares (SYN-001253), and "five directors holding
  shares" followed by a list of four (SYN-001085). The people check catches wrong names and stakes but not wrong
  counts.
- **A fact-sheet bug:** the fact sheet says "2 years of accounts, FY2022 to FY2024" when FY2023 is missing
  (SYN-001253).
- **"Judgment entered":** I report this with "outcome unstated", because the record doesn't say who won. The judge
  read it as a loss for the defendant. The team should decide which reading is right.

## 4. What I'd do next, and how I'd keep improving it

**This week, in order:**

1. **Collect the labels.** Have an analyst label the 15 companies (about 1 to 2 hours) and do the blind comparison,
   then run `just evaluate`. If the rules disagree with the analyst, change the rules, not the prompts. With 15
   companies it's easy to overfit, so I'd keep a few back as a check.
2. **Settle the policy questions with the team:**
   - Is leverage above 2x a red flag?
   - Should negative working capital, or a profit drop without a loss, count?
   - What does a "judgment entered" against the company mean?
   - Hard 120 words, or scaled with the number of red flags?
3. **Fix the known v3 problems:**
   - Add a count check for ownership statements.
   - Write the litigation headline into the fact sheet as a finished sentence, instead of leaving the model to phrase
     it.
   - Fix the wording of gaps between financial years.
   - Run the checks again after the repair, and keep the draft if the repair made things worse.
4. **Build a better judge:**
   - Use a different model family from the writer, so it isn't grading its own work.
   - Ask it narrow yes/no questions about one claim at a time instead of an open-ended review.
   - Measure it against the hand labels before using its scores.

**To keep improving it once the team uses it:**

- **Collect feedback where the summary is read.** Add "this summary was wrong or missed something" to the viewer,
  with a reason. Each report becomes a labelled example.
- **Keep a regression set.** Every labelled company becomes a test case, and every change to a prompt, rule or model
  runs against all of them before it ships. The response cache makes reruns cheap. Rules and prompts get versioned
  together, because a summary depends on both.
- **Track a few numbers over time:**
  - red-flag recall on labelled companies;
  - false alarms;
  - the factual error rate from a weekly hand check of 10 random summaries;
  - how long analysts take to make the call with the summary compared with without it.
- **Watch the data.** New case types, new fields or new kinds of company will slip past the rules without any
  error, so the fact sheet should report anything it doesn't recognise rather than ignore it.

What I wouldn't do yet is fine-tune a model. The failures I found are in policy and wording, and the rules and the
checks fix those more cheaply and more visibly.

## How I used AI tools

- **Claude Code** (Anthropic), run in a cloud session, was my pair programmer:
  - It proposed options at each decision point. I chose the purpose (red flags first), the design comparison (raw
    record against facts-first), the evaluation methods and the length.
  - It wrote most of the code and the labelling page, and the first draft of this case study. I reviewed the code,
    checked the summaries and results against the records, and verified this case study before submitting. I can
    explain every part of it.
  - It also ran the generation and evaluation.
- **Google Gemini** (`gemini-3.5-flash-lite`, free tier) writes the summaries and acts as the LLM judge.
  `gemini-3.6-flash` was tried first and dropped because of its daily quota.
