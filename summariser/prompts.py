"""Prompts for each summary version.

v1 and v2 share the same output spec word for word. The only differences are what the model reads (the raw record vs
the fact sheet) and who decides what counts as a red flag (the model vs the rules in facts.py). That keeps the
comparison between them about the design, not about prompt wording.
"""

import json

from summariser import facts
from summariser.data import Record

SYSTEM = """You write the summary a supplier-vetting analyst reads first, to decide whether a company deserves a \
closer look before the team works with it. The analyst will read the full record afterwards if needed, so the \
summary's job is to surface what matters, accurately, in under a minute of reading."""

OUTPUT_SPEC = """Write the summary in Markdown, 80 to 120 words in total, in exactly this shape:

**Red flags:** <every red flag, most severe first, separated by semicolons, each with its key number or date>

(or, when there are none, exactly: **Red flags:** None found in the record.)

- **Business:** what it does, where, how old it is, and its status.
- **Finances:** size, trend, profitability and balance sheet, naming the financial year (e.g. FY2024).
- **People:** who controls it, and any recent change in directors or owners.
- **Litigation:** cases against the company versus cases it brought, or "None on record."
- **Gaps:** what the record doesn't tell you. Leave this bullet out if nothing is missing or dated.

Rules:
- Use only facts in the input. Never guess, and never recommend approving or rejecting the company.
- Write money as RM with k or m (RM 850k, RM 5.2m) and percentages with at most one decimal.
- People are anonymised as Director 1, Shareholder 2 and so on; refer to them that way.
- Output only the summary: no preamble, no code fences."""

V1_TASK = """Below is the company's full record as JSON, as of 31 December 2025. Decide for yourself what counts as \
a red flag: anything that should make a vetting analyst look closer before working with this company."""

V2_TASK = """Below is a fact sheet computed from the company's record (as of 31 December 2025). Its "Red flags" \
section lists, most severe first, everything that counts as a red flag under the team's rules. Your red-flags line \
must cover every one of them (you may merge two that describe the same thing) and nothing else: don't promote items \
from "Context" or add red flags of your own. Context items can go in the bullets. Use only numbers that appear in \
the fact sheet."""


def v1_messages(record: Record) -> list[dict[str, str]]:
    body = json.dumps(record, ensure_ascii=False, indent=1)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{OUTPUT_SPEC}\n\n{V1_TASK}\n\n```json\n{body}\n```"},
    ]


def v2_messages(record: Record) -> list[dict[str, str]]:
    sheet = facts.build(record, rev=2).render()
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{OUTPUT_SPEC}\n\n{V2_TASK}\n\n{sheet}"},
    ]


# v3 fixes what the v2 evaluation found: the old line about anonymised names led the model to relabel owners as
# "Shareholder 2" when the record calls them "Director 5" (17 of 50 v2 summaries), so it now says to copy names exactly.
OUTPUT_SPEC_V3 = OUTPUT_SPEC.replace(
    "- People are anonymised as Director 1, Shareholder 2 and so on; refer to them that way.",
    "- Refer to every person exactly as the input names them (e.g. Director 3), never by their position in a list. "
    "Only say directors own the company if the input says which directors hold shares.",
)


def v3_messages(record: Record) -> list[dict[str, str]]:
    sheet = facts.build(record, rev=3).render()
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{OUTPUT_SPEC_V3}\n\n{V2_TASK}\n\n{sheet}"},
    ]


# gemini-3.6-flash was the first choice, but its free tier allows 20 requests a day (found on the first full run).
# 3.5 Flash-Lite has a separate, larger quota and answers without a reasoning pass, so it is also much faster.
WRITER_MODEL = "gemini-3.5-flash-lite"

REPAIR_TASK = """Your summary has these problems:
{problems}

Rewrite it to fix them, keeping the same format and everything else that was right. Output only the summary."""

VERSIONS = {
    "v1-baseline": {"messages": v1_messages, "model": WRITER_MODEL},
    "v2-facts-first": {"messages": v2_messages, "model": WRITER_MODEL},
    # v2 with the fixes its evaluation pointed to (names copied exactly, plainer ownership and location facts), plus
    # one check-and-repair round: the automatic checks run on the draft, and any problem they find goes back to the
    # model as a specific instruction. Drafts are kept in summaries/v3-checked-draft.jsonl to measure the repair.
    "v3-checked": {"messages": v3_messages, "model": WRITER_MODEL, "repair": True},
}
