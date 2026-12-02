"""Load the company records."""

import json
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
COMPANIES = ROOT / "data" / "companies.jsonl"
SUMMARIES = ROOT / "summaries"
RUNS = ROOT / "runs"
EVAL = ROOT / "eval"

# The README: "the records are as of 31 December 2025". Every "recent" or "how old" judgement is relative to this.
AS_OF = date(2025, 12, 31)

# The 15 companies hand-labelled as ground truth. Chosen so every kind of signal in the data appears at least once,
# plus clean controls and records that invite a false alarm. See CASE_STUDY.md.
LABEL_SAMPLE = [
    "SYN-000029",  # clean financials, but the 58% shareholder became a director in Nov 2025
    "SYN-000217",  # disclaimer of audit opinion, otherwise healthy
    "SYN-000267",  # 5 cases, all as plaintiff; renamed in 2025
    "SYN-000282",  # clean control
    "SYN-000286",  # defendant in 6 cases, incl. a winding-up petition
    "SYN-000381",  # 51% owned by "Gemilang Holdings" (a different company to SYN-001203's)
    "SYN-000451",  # negative equity, losses, renamed Nov 2025
    "SYN-000545",  # winding up, going-concern doubt, 8 cases as defendant
    "SYN-000546",  # RM 266m revenue, loss-making
    "SYN-001085",  # clean control
    "SYN-001203",  # no financials, 70% owned by another "Gemilang Holdings"
    "SYN-001212",  # winding up, 8 cases
    "SYN-001389",  # strong revenue, 3 winding-up petitions against it
    "SYN-001569",  # disclaimer of audit opinion
    "SYN-001970",  # 5 cases, all as plaintiff; two years of accounts
]

Record = dict[str, Any]


def load_companies() -> list[Record]:
    with COMPANIES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id() -> dict[str, Record]:
    return {r["registrationNumber"]: r for r in load_companies()}
