"""LLM-based evaluation: a rubric judge and a reader test.

    uv run python -m summariser.judge judge v1-baseline v2-facts-first
    uv run python -m summariser.judge reader v1-baseline v2-facts-first
    uv run python -m summariser.judge labels v1-baseline v2-facts-first

judge:  a model reads the full raw record (not the fact sheet, so it is independent of the rules in facts.py) and the
        summary, lists factual errors, missed issues and overstatements, and scores four criteria from 1 to 5.
reader: a model reads only the summary and decides whether it would take a closer look at the company. Comparing
        that call with the hand labels (made from the full record) measures whether the summary carries the
        information the decision needs.
labels: for the hand-labelled companies, checks each summary against the analyst's own notes on what it must and
        must not say.

Neither is trusted blindly: eval.py measures how often each agrees with the hand labels.
"""

import json
import os
import sys
from typing import Any

from summariser import llm
from summariser.checks import load_version
from summariser.data import EVAL, ROOT, by_id

LABELS = ROOT / "labels"

# The strongest model with free quota left. It also wrote the summaries, so any bias towards its own writing applies
# to every version equally: comparisons between versions stay fair, absolute scores deserve caution, and agreement
# with the hand labels says how far to trust it. Gemma 4 31B was the planned independent judge but was overloaded.
# Override with JUDGE_MODEL=...
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.5-flash-lite")

JUDGE_SYSTEM = """You are a senior analyst on a team that vets companies before choosing them as suppliers or project \
partners. You audit the short summaries the team reads first, to decide whether a company deserves a closer look. \
You are strict about accuracy and about whether the summary would lead a colleague to the right decision."""

JUDGE_TASK = """Audit the summary below against the company's full record (JSON, as of 31 December 2025).

Return only JSON, in this shape:
{{
  "factual_errors": [{{"claim": "...", "problem": "..."}}],
  "missed_issues": [{{"issue": "...", "importance": "high|medium|low"}}],
  "overstated": [{{"claim": "...", "problem": "..."}}],
  "scores": {{"accuracy": 1-5, "coverage": 1-5, "calibration": 1-5, "clarity": 1-5}},
  "closer_look": "yes|no",
  "closer_look_reason": "..."
}}

Definitions:
- factual_errors: statements the record contradicts or doesn't support: wrong numbers, years or direction (e.g. \
calling the company a defendant when it is the plaintiff), invented facts. Rounding to the stated precision is fine.
- missed_issues: things in the record a vetting analyst needs for the closer-look decision that the summary leaves \
out. Only list what would change or materially inform the decision.
- overstated: risks presented as more serious than the record supports, or non-issues presented as red flags.
- accuracy: 5 no errors; 4 one minor slip; 3 one material error; 2 several errors; 1 misleading.
- coverage: 5 nothing material missing; 3 one important issue missing; 1 the main issue is missing.
- calibration: 5 emphasis matches severity; 3 some noise or underplaying; 1 alarm where none is due, or calm where \
alarm is due.
- clarity: 5 an analyst gets the picture in 30 seconds; 1 hard to scan or vague.
- closer_look: your own call from the full record: does this company deserve a closer look before the team works \
with it?

Summary:
<<<
{summary}
>>>

Record:
```json
{record}
```"""

READER_SYSTEM = """You are an analyst on a team that vets companies before choosing them as suppliers or project \
partners."""

READER_TASK = """Based only on the summary below, would you take a closer look at this company before the team works \
with it? A closer look means something here needs an analyst's attention first.

Return only JSON: {{"closer_look": "yes|no", "reason": "one sentence"}}

Summary:
<<<
{summary}
>>>"""


LABELS_TASK = """A vetting analyst read this company's full record and wrote what its summary must tell them, and what \
it must not say or imply. Check the summary against their notes.

Return only JSON, in this shape:
{{
  "must_mention": [{{"point": "...", "covered": true|false}}],
  "must_not_say_violated": true|false,
  "explanation": "one or two sentences"
}}

Split the analyst's "must tell me" note into its separate points. A point is covered if the summary conveys it, in \
any wording, accurately. If a note is empty, return an empty list or false.

Analyst's "must tell me": {must}
Analyst's "must not say or imply": {must_not}

Summary:
<<<
{summary}
>>>"""


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def load_labels() -> dict[str, dict[str, Any]]:
    path = LABELS / "hand_labels.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["registrationNumber"]: r for r in rows}


def run(mode: str, version: str, model: str = JUDGE_MODEL, offline: bool = False) -> dict[str, Any]:
    companies = by_id()
    out: dict[str, Any] = {}
    summaries = load_version(version)
    labels = load_labels()
    if mode == "labels":
        summaries = {k: v for k, v in summaries.items() if k in labels}
    for i, (reg, summary) in enumerate(summaries.items(), start=1):
        if mode == "labels":
            lab = labels[reg]
            messages = [
                {"role": "system", "content": READER_SYSTEM},
                {
                    "role": "user",
                    "content": LABELS_TASK.format(
                        must=lab.get("mustMention") or "(empty)",
                        must_not=lab.get("mustNotSay") or "(empty)",
                        summary=summary,
                    ),
                },
            ]
        elif mode == "judge":
            record = json.dumps(companies[reg], ensure_ascii=False, indent=1)
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": JUDGE_TASK.format(summary=summary, record=record)},
            ]
        else:
            messages = [
                {"role": "system", "content": READER_SYSTEM},
                {"role": "user", "content": READER_TASK.format(summary=summary)},
            ]
        reply = llm.chat(messages, model, temperature=0.0, json_mode=True, offline=offline)
        try:
            out[reg] = parse_json(reply.text)
        except json.JSONDecodeError:
            out[reg] = {"error": "unparseable", "raw": reply.text}
        print(f"[{mode} {version} {i}/{len(summaries)}] {reg}{' (cached)' if reply.cached else ''}")
    EVAL.mkdir(exist_ok=True)
    (EVAL / f"{mode}-{version}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    args = sys.argv[1:]
    offline = "--offline" in args
    args = [a for a in args if a != "--offline"]
    if not args or args[0] not in ("judge", "reader", "labels"):
        raise SystemExit(__doc__)
    for version in args[1:]:
        run(args[0], version, offline=offline)


if __name__ == "__main__":
    main()
