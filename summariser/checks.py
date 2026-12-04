"""Automatic checks on a summary version. No model calls, so they're free to re-run on every change.

    uv run python -m summariser.checks v1-baseline v2-facts-first

For each summary:
- format:    starts with the red-flags line, has the bullet labels, and is 80 to 120 words.
- grounding: every RM amount, percentage, multiple, year and count in the summary matches a value in the record, or a
             value derived from it in the fact sheet, within the rounding the summary used.
- recall:    each red flag the rules found is mentioned in the red-flags line (keyword patterns per flag).
- alarms:    the red-flags line lists something when the rules found nothing.
- traps:     known ways to misread this data (see TRAPS below).

Writes eval/checks-<version>.json with per-company detail, and prints a comparison table.
"""

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Any

from summariser import facts
from summariser.data import EVAL, SUMMARIES, Record, by_id

WORD_MIN, WORD_MAX = 80, 120
LABELS = ["Business", "Finances", "People", "Litigation"]

# Keyword patterns that count as mentioning each rule flag, applied to the red-flags line (lower-cased).
FLAG_PATTERNS = {
    "status_not_active": r"wound up|winding[- ]up(?! petition)|liquidat",
    "winding_up_petition_pending": r"winding[- ]up petition",
    "winding_up_petition_judged": r"winding[- ]up (petition|order)|wound up|winding[- ]up(?! petition)",
    "winding_up_petition_past": r"winding[- ]up petition",
    "audit_disclaimer": r"disclaim",
    "going_concern": r"going[- ]concern",
    "audit_other": r"audit",
    "negative_equity": r"negative (total |shareholders'? )?equity|liabilities exceed|deficit|negative net assets|"
    r"equity of -",
    "high_leverage": r"leverag|gearing|liabilities (are|were|at|of)?\s*[\d.]+x|[\d.]+x (equity|its equity)|"
    r"debt[- ]to[- ]equity|liabilities/equity|equity[^;]{0,30}(eroded|thin|depleted)|thin equity|"
    r"liabilities[^;]{0,40}(against|versus|vs\.?)[^;]{0,30}equity|equity[^;]{0,40}(against|versus|vs\.?)[^;]{0,30}liabilit",
    "losses_cash": r"loss|negative operating cash|unprofitable|cash burn|operating cash outflow",
    "weak_debt_service": r"debt service|interest cover|covers? interest|coverage",
    "low_liquidity": r"quick ratio|liquidity|current liabilities|working capital|current ratio",
    "revenue_decline": r"revenue[^;]{0,40}(fell|declin|drop|down|decreas|shr[ai]nk|contract|slump)|"
    r"(fall|declin|drop)\w*[^;]{0,15}revenue",
    "litigation_against": r"sued|defendant|against (the company|it)|cases? against|claims? against|"
    r"pending (case|claim|lawsuit|litigation|suit)|lawsuits?|litigation",
    "control_change": r"control|largest shareholder|majority (shareholder|owner)|"
    r"\d+(\.\d+)?%[^;]{0,60}(appoint|joined|became)|(appoint|joined|became)[^;]{0,60}\d+(\.\d+)?%",
    "no_financials": r"no financ|financial (statements|data|information)[^;]{0,20}(not|un)available|no accounts|"
    r"without financ|missing financ",
}

NONE_LINE = re.compile(r"red flags:\**\s*none", re.I)


@dataclass
class Result:
    registration_number: str
    words: int
    format_ok: bool
    format_problems: list[str]
    numbers_total: int
    ungrounded: list[str]
    rule_flags: list[str]
    missed_flags: list[str]
    false_alarm: bool
    traps: list[str] = field(default_factory=list)
    misattributed: list[str] = field(default_factory=list)


# ---------- numbers in the record ----------


def _walk(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in _walk(x)]
    if isinstance(obj, list):
        return [v for x in obj for v in _walk(x)]
    return []


@dataclass
class Allowed:
    money: list[float]
    percent: list[float]
    multiple: list[float]
    years: set[int]
    ints: set[int]
    days: set[tuple[int, str]]
    iso_dates: set[str]


def allowed_values(record: Record) -> Allowed:
    years = sorted(record["financials"]["years"], key=lambda y: y["financialYear"])
    sheet = facts.build(record).render()
    money = [abs(v) for v in _walk(record["financials"]) + _walk(record["litigation"]) + [record["profile"]["shareCapital"]]]
    money += [abs(v) for v in _parse_money(sheet)]
    ratios = [v for y in years for v in _walk(y["ratiosAndMetrics"])]
    holdings = [s["percentage"] for s in record["relationships"]["shareholders"]]
    percent = [abs(r * 100) for r in ratios] + holdings + [abs(v) for v in _parse_percent(sheet)]
    percent.append(sum(holdings))
    for i in range(1, len(holdings) + 1):  # combined stakes, e.g. "Directors 1 and 2 hold 70%"
        percent += [sum(c) for c in combinations(holdings, i)] if len(holdings) <= 8 else []
    # year-on-year and first-to-last changes of every statement line, in case a summary computes its own
    for a, b in combinations(years, 2):
        for k, va in a["statements"].items():
            vb = b["statements"].get(k)
            if va and vb is not None:
                percent.append(abs((vb - va) / abs(va) * 100))
    for key in years[0]["statements"] if years else []:  # multi-year totals, e.g. "losses totalling RM 17.9m"
        vals = [y["statements"][key] for y in years]
        money += [abs(sum(vals[i:j])) for i in range(len(vals)) for j in range(i + 2, len(vals) + 1)]
    multiple = [abs(r) for r in ratios] + [abs(v) for v in _parse_multiple(sheet)]
    for y in years:  # simple multiples a summary might compute, e.g. liabilities vs equity
        s = y["statements"]
        if s["totalEquity"]:
            multiple.append(abs(s["totalLiabilities"] / s["totalEquity"]))

    year_set = {2025}
    for d in _dates(record):
        year_set.add(d.year)
    year_set |= {y["financialYear"] for y in years}

    rel, cases = record["relationships"], record["litigation"]["cases"]
    ints = {len(rel["directors"]), len(rel["shareholders"]), len(cases), len(years), 12}
    for key in ("role", "status", "caseType"):
        groups: dict[str, int] = {}
        for c in cases:
            groups[c[key]] = groups.get(c[key], 0) + 1
        ints |= set(groups.values())
    for c1 in ("defendant", "plaintiff"):
        sub = [c for c in cases if c["role"] == c1]
        for st in {c["status"] for c in sub}:
            ints.add(sum(c["status"] == st for c in sub))
        ints.add(sum(1 for c in sub if c["filedOn"].startswith("2025")))
    inc = date.fromisoformat(record["profile"]["incorporationDate"])
    age = (date(2025, 12, 31) - inc).days / 365.25
    ints |= {int(age), round(age), int(age) + 1}
    ints |= {round(v) for v in _parse_plain(sheet)}
    ints |= {round(r) for r in ratios if r is not None and abs(r) < 400}  # day counts
    ints |= set(range(4))  # "none", "one", "both" style counts
    days = {(d.day, f"{d:%b}".lower()) for d in _dates(record)} | {(31, "dec")}
    iso_dates = {d.isoformat() for d in _dates(record)} | {"2025-12-31"}
    return Allowed(money, percent, multiple, year_set, ints, days, iso_dates)


def _dates(record: Record) -> list[date]:
    out = [date.fromisoformat(record["profile"]["incorporationDate"])]
    out += [date.fromisoformat(f["changedOn"]) for f in record["profile"]["formerNames"]]
    out += [date.fromisoformat(d["appointedOn"]) for d in record["relationships"]["directors"]]
    out += [date.fromisoformat(y["financialYearEnd"]) for y in record["financials"]["years"]]
    out += [date.fromisoformat(c["filedOn"]) for c in record["litigation"]["cases"]]
    return out


# ---------- numbers in a summary ----------

MONEY = re.compile(r"(-)?\s?RM\s?(-)?\s?(\d[\d,]*(?:\.\d+)?)\s?(k|m|mil|million|bn|billion)?\b", re.I)
PERCENT = re.compile(r"([-+]?\d+(?:\.\d+)?)\s?%")
MULTIPLE = re.compile(r"(\d+(?:\.\d+)?)\s?(?:x\b|\u00d7|times\b)")
RATIO_WORDS = re.compile(r"\b(?:ratio|cover(?:age)?)\s+(?:of|was|is|at|stood at)?\s*(\d+\.\d+)\b", re.I)
YEAR = re.compile(r"\b(?:FY)?(19[5-9]\d|20[0-3]\d)\b")
ISO_DATE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})(?:-(\d{2}))?\b")
IDENTIFIERS = re.compile(r"(Director|Shareholder|Audit Firm)\s+\d+|SYN-\d+|CASE-\d+-\d+", re.I)
PLAIN = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.%])")
MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS})[a-z]*\b", re.I)
SCALE = {"k": 1e3, "m": 1e6, "mil": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _parse_money(text: str) -> list[float]:
    return [_money_value(m) for m in MONEY.finditer(text)]


def _money_value(m: re.Match[str]) -> float:
    num = float(m.group(3).replace(",", ""))
    return num * SCALE.get((m.group(4) or "").lower(), 1)


def _parse_percent(text: str) -> list[float]:
    return [float(m.group(1)) for m in PERCENT.finditer(text)]


def _parse_multiple(text: str) -> list[float]:
    return [float(m.group(1)) for m in MULTIPLE.finditer(text)]


def _parse_plain(text: str) -> list[float]:
    text = IDENTIFIERS.sub(" ", text)
    for pat in (MONEY, PERCENT, MULTIPLE, YEAR):
        text = pat.sub(" ", text)
    return [float(m.group(1)) for m in PLAIN.finditer(text)]


def _close(value: float, candidates: list[float], tol: float) -> bool:
    return any(abs(value - c) <= tol + 0.005 * abs(c) for c in candidates)


def ground(summary: str, allowed: Allowed) -> tuple[int, list[str]]:
    """Return (number of numeric claims, the ones that match nothing in the record)."""
    text = summary.replace("**", "")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    bad: list[str] = []
    total = 0
    spans: list[tuple[int, int]] = []

    def taken(m: re.Match[str]) -> bool:
        return any(a <= m.start() < b for a, b in spans)

    spans.extend(m.span() for m in IDENTIFIERS.finditer(text))
    for m in MONEY.finditer(text):
        if taken(m):
            continue
        spans.append(m.span())
        total += 1
        unit = SCALE.get((m.group(4) or "").lower(), 1)
        tol = 0.5 * 10 ** -_decimals(m.group(3)) * unit
        if not _close(_money_value(m), allowed.money, tol):
            bad.append(m.group(0).strip())
    for m in PERCENT.finditer(text):
        if taken(m):
            continue
        spans.append(m.span())
        total += 1
        if not _close(abs(float(m.group(1))), allowed.percent, 0.5 * 10 ** -_decimals(m.group(1))):
            bad.append(m.group(0))
    for pat in (MULTIPLE, RATIO_WORDS):
        for m in pat.finditer(text):
            if taken(m):
                continue
            spans.append(m.span())
            total += 1
            if not _close(float(m.group(1)), allowed.multiple, 0.5 * 10 ** -_decimals(m.group(1))):
                bad.append(m.group(0))
    for m in ISO_DATE.finditer(text):
        spans.append(m.span())
        total += 1
        if not any(iso.startswith(m.group(0)) for iso in allowed.iso_dates):
            bad.append(m.group(0))
    for m in YEAR.finditer(text):
        if taken(m):
            continue
        spans.append(m.span())
        total += 1
        if int(m.group(1)) not in allowed.years:
            bad.append(m.group(0))
    for m in DAY_MONTH.finditer(text):
        if taken(m):
            continue
        spans.append(m.span())
        total += 1
        if (int(m.group(1)), m.group(2).lower()[:3]) not in allowed.days:
            bad.append(m.group(0))
    for m in PLAIN.finditer(text):
        if taken(m):
            continue
        total += 1
        v = float(m.group(1))
        is_count = v.is_integer() and int(v) in allowed.ints
        is_ratio = not v.is_integer() and _close(v, allowed.multiple, 0.5 * 10 ** -_decimals(m.group(1)))
        if not (is_count or is_ratio):
            bad.append(m.group(0))
    return total, bad


# ---------- the checks ----------


PERSON = re.compile(r"\b(?:Director|Shareholder) \d+\b")
# A stake written just after a name ("Director 3 (87.78%)", "Director 3 holds 87.78%"); the gap may not contain "and",
# another number or a clause break, so "Director 1 and 36.09% shareholder Director 2" is not read as Director 1's stake.
PERSON_STAKE = re.compile(r"\b((?:Director|Shareholder) \d+)\b((?:(?!\band\b)[^%;.,\d]){0,20}?)(\d+(?:\.\d+)?)%")


def attribution(summary: str, record: Record) -> list[str]:
    """People named who aren't in the record, and stakes given to the wrong person."""
    rel = record["relationships"]
    names = {d["name"] for d in rel["directors"]} | {s["name"] for s in rel["shareholders"]}
    holdings = {s["name"]: s["percentage"] for s in rel["shareholders"]}
    problems = [f"'{n}' is not in the record" for n in sorted(set(PERSON.findall(summary)) - names)]
    for name, _gap, value in PERSON_STAKE.findall(summary):
        if name in holdings and abs(holdings[name] - float(value)) > 0.06:
            problems.append(f"{name} holds {holdings[name]:g}%, not {value}%")
        elif name in names and name not in holdings:
            problems.append(f"{name} holds no shares, not {value}%")
    return problems


def red_flag_line(summary: str) -> str:
    first = summary.strip().splitlines()[0] if summary.strip() else ""
    return first if "red flags" in first.lower() else ""


def check_format(summary: str) -> list[str]:
    problems = []
    if not red_flag_line(summary):
        problems.append("does not open with the red-flags line")
    problems.extend(
        f"missing '{label}' bullet" for label in LABELS if not re.search(rf"^\s*[-*]\s+\*\*{label}:?\*\*", summary, re.M)
    )
    words = len(summary.split())
    if not WORD_MIN <= words <= WORD_MAX:
        problems.append(f"{words} words")
    return problems


TRAPS = {
    # The leverage ratio is negative when equity is negative; that is not "low leverage".
    "negative_leverage_misread": lambda s, r, _sheet: (
        any((y["ratiosAndMetrics"]["capitalStructure"].get("leverageRatio") or 0) < 0 for y in r["financials"]["years"])
        and re.search(r"low (leverage|gearing|debt)|conservative(ly)? (leverage|gear|financ)", s, re.I) is not None
    ),
    # Claiming later accounts are missing when, at the record date, they weren't due yet.
    "invented_filing_gap": lambda s, r, sheet: (
        bool(r["financials"]["years"])
        and not any(f.code == "accounts_overdue" for f in sheet.flags)
        and re.search(
            r"FY ?2025[^.;]{0,60}(missing|not (yet )?(filed|available|provided|lodged)|absent|overdue)|"
            r"(missing|no|lacks?|absent|overdue)[^.;]{0,40}FY ?2025",
            s,
            re.I,
        )
        is not None
    ),
    # Litigation in the red-flags line when every case was brought by the company.
    "plaintiff_litigation_as_red_flag": lambda s, r, _sheet: (
        bool(r["litigation"]["cases"])
        and all(c["role"] == "plaintiff" for c in r["litigation"]["cases"])
        and re.search(r"litigat|lawsuit|court|case|claim|su(ed|ing)", red_flag_line(s), re.I) is not None
        and not NONE_LINE.search(red_flag_line(s))
    ),
}


def check(summary: str, record: Record) -> Result:
    sheet = facts.build(record)
    total, bad = ground(summary, allowed_values(record))
    line = red_flag_line(summary).lower()
    reds = sheet.red_flags
    missed = [f.code for f in reds if not re.search(FLAG_PATTERNS.get(f.code, r"$^"), line)]
    says_none = bool(NONE_LINE.search(line))
    if says_none:
        missed = [f.code for f in reds]
    problems = check_format(summary)
    return Result(
        registration_number=record["registrationNumber"],
        words=len(summary.split()),
        format_ok=not problems,
        format_problems=problems,
        numbers_total=total,
        ungrounded=bad,
        rule_flags=[f.code for f in reds],
        missed_flags=missed,
        false_alarm=not reds and bool(line) and not says_none,
        traps=[name for name, test in TRAPS.items() if test(summary, record, sheet)],
        misattributed=attribution(summary, record),
    )


def repair_feedback(summary: str, record: Record) -> list[str]:
    """Problems the writer can fix, phrased as instructions. Used by the check-and-repair step (v3)."""
    sheet = facts.build(record)
    result = check(summary, record)
    notes = []
    if result.words > WORD_MAX:
        notes.append(f"It is {result.words} words; the limit is {WORD_MAX}. Cut the least decision-relevant detail.")
    notes.extend(p.capitalize() + "." for p in result.format_problems if "words" not in p)
    if result.ungrounded:
        notes.append(
            "These figures don't appear in the fact sheet: "
            + ", ".join(f"'{b}'" for b in result.ungrounded)
            + ". Remove them or use the fact sheet's figures exactly."
        )
    if result.misattributed:
        notes.append(
            "People are misnamed: " + "; ".join(result.misattributed) + ". Use the names exactly as the fact sheet gives them."
        )
    by_code = {f.code: f for f in sheet.red_flags}
    notes.extend(f"The red-flags line leaves out: {by_code[code].text}" for code in result.missed_flags if code in by_code)
    if result.false_alarm:
        notes.append("The fact sheet has no red flags, so the red-flags line must say exactly: None found in the record.")
    return notes


def load_version(version: str) -> dict[str, str]:
    path = SUMMARIES / f"{version}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["registrationNumber"]: r["summary"] for r in rows}


def score(version: str, ids: list[str] | None = None) -> dict[str, Any]:
    companies = by_id()
    summaries = load_version(version)
    if ids:
        summaries = {k: v for k, v in summaries.items() if k in ids}
    results = [check(text, companies[reg]) for reg, text in summaries.items()]
    n = len(results)
    flags_total = sum(len(r.rule_flags) for r in results)
    flags_missed = sum(len(r.missed_flags) for r in results)
    nums = sum(r.numbers_total for r in results)
    bad = sum(len(r.ungrounded) for r in results)
    no_flag_cos = [r for r in results if not r.rule_flags]
    return {
        "version": version,
        "companies": n,
        "format_ok": sum(r.format_ok for r in results) / n,
        "words_median": sorted(r.words for r in results)[n // 2],
        "words_in_range": sum(WORD_MIN <= r.words <= WORD_MAX for r in results) / n,
        "numbers_checked": nums,
        "numbers_grounded": 1 - bad / nums if nums else 1.0,
        "summaries_with_ungrounded_number": sum(bool(r.ungrounded) for r in results) / n,
        "red_flag_recall": 1 - flags_missed / flags_total if flags_total else 1.0,
        "companies_missing_a_red_flag": sum(bool(r.missed_flags) for r in results),
        "false_alarm_rate": sum(r.false_alarm for r in no_flag_cos) / len(no_flag_cos) if no_flag_cos else 0.0,
        "summaries_misnaming_people": sum(bool(r.misattributed) for r in results) / n,
        "trap_hits": {t: sum(t in r.traps for r in results) for t in TRAPS},
        "detail": [r.__dict__ for r in results],
    }


def main() -> None:
    versions = sys.argv[1:] or sorted(p.stem for p in SUMMARIES.glob("*.jsonl"))
    EVAL.mkdir(exist_ok=True)
    reports = []
    for v in versions:
        rep = score(v)
        (EVAL / f"checks-{v}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        reports.append(rep)
    rows = [
        ("companies", "{:d}"),
        ("format_ok", "{:.0%}"),
        ("words_median", "{:d}"),
        ("words_in_range", "{:.0%}"),
        ("numbers_checked", "{:d}"),
        ("numbers_grounded", "{:.1%}"),
        ("summaries_with_ungrounded_number", "{:.0%}"),
        ("red_flag_recall", "{:.0%}"),
        ("companies_missing_a_red_flag", "{:d}"),
        ("false_alarm_rate", "{:.0%}"),
        ("summaries_misnaming_people", "{:.0%}"),
    ]
    width = max(len(v) for v in versions) + 2
    print("metric".ljust(34) + "".join(v.rjust(width) for v in versions))
    for key, fmt in rows:
        print(key.ljust(34) + "".join(fmt.format(r[key]).rjust(width) for r in reports))
    for t in TRAPS:
        print(f"trap: {t}".ljust(34) + "".join(str(r["trap_hits"][t]).rjust(width) for r in reports))


if __name__ == "__main__":
    main()
