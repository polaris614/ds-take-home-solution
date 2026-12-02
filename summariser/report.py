"""Combine every evaluation into eval/REPORT.md.

    uv run python -m summariser.report v1-baseline v2-facts-first

Reads what the other scripts saved (eval/checks-*.json, eval/judge-*.json, eval/reader-*.json, eval/labels-*.json and
labels/hand_labels.jsonl). Makes no model calls.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from summariser import facts
from summariser.checks import score
from summariser.data import EVAL, LABEL_SAMPLE, by_id
from summariser.judge import load_labels

# Which rule themes answer each issue an analyst can tick in the labelling tool.
ISSUE_TO_FLAGS = {
    "insolvency": {
        "status_not_active",
        "winding_up_petition_pending",
        "winding_up_petition_judged",
        "winding_up_petition_past",
        "negative_equity",
    },
    "litigation_against": {
        "litigation_against",
        "winding_up_petition_pending",
        "winding_up_petition_judged",
        "winding_up_petition_past",
    },
    "audit": {"audit_disclaimer", "going_concern", "audit_other"},
    "losses_cash": {"losses_cash"},
    "balance_sheet": {"negative_equity", "high_leverage", "low_liquidity", "weak_debt_service"},
    "decline": {"revenue_decline"},
    "control_change": {"control_change"},
    "ownership_structure": set(),
    "data_gaps": {"no_financials"},
    "name_change": set(),
}


def _load(name: str) -> dict[str, Any]:
    path = EVAL / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _agreement(pairs: list[tuple[str, str]]) -> str:
    pairs = [(a, b) for a, b in pairs if a in ("yes", "no") and b in ("yes", "no")]
    if not pairs:
        return "n/a"
    agree = sum(a == b for a, b in pairs)
    return f"{agree}/{len(pairs)} ({agree / len(pairs):.0%})"


def section_checks(versions: list[str]) -> list[str]:
    reps = [score(v) for v in versions]
    rows = [
        ("Summaries", "companies", "{:d}"),
        ("Follows the format", "format_ok", "{:.0%}"),
        ("Median words", "words_median", "{:d}"),
        ("Within 80 to 120 words", "words_in_range", "{:.0%}"),
        ("Numbers checked", "numbers_checked", "{:d}"),
        ("Numbers that match the record", "numbers_grounded", "{:.1%}"),
        ("Summaries with an unmatched number", "summaries_with_ungrounded_number", "{:.0%}"),
        ("Rule red flags named in the red-flags line", "red_flag_recall", "{:.0%}"),
        ("Companies with a rule red flag left out", "companies_missing_a_red_flag", "{:d}"),
        ("Red flags listed where the rules found none", "false_alarm_rate", "{:.0%}"),
        ("Summaries naming a person or stake wrongly", "summaries_misnaming_people", "{:.0%}"),
    ]
    out = [
        "## Automatic checks (all companies, no model calls)",
        "",
        "| | " + " | ".join(versions) + " |",
        "|---|" + "---:|" * len(versions),
    ]
    for label, key, fmt in rows:
        out.append(f"| {label} | " + " | ".join(fmt.format(r[key]) for r in reps) + " |")
    out.extend(
        f"| Trap: {trap.replace('_', ' ')} | " + " | ".join(str(r["trap_hits"][trap]) for r in reps) + " |"
        for trap in reps[0]["trap_hits"]
    )
    out.append("")
    out.append("Unmatched numbers, for review:")
    out.append("")
    for r in reps:
        bad = [(d["registration_number"], d["ungrounded"]) for d in r["detail"] if d["ungrounded"]]
        out.append(f"- **{r['version']}**: " + ("; ".join(f"{reg} {', '.join(b)}" for reg, b in bad) or "none"))
    out.append("")
    return out


def section_judge(versions: list[str]) -> list[str]:
    judged = {v: _load(f"judge-{v}.json") for v in versions}
    if not any(judged.values()):
        return []
    out = [
        "## LLM judge (reads the raw record, not the fact sheet)",
        "",
        "| | " + " | ".join(versions) + " |",
        "|---|" + "---:|" * len(versions),
    ]
    for crit in ("accuracy", "coverage", "calibration", "clarity"):
        vals = []
        for v in versions:
            scores = [j["scores"][crit] for j in judged[v].values() if "scores" in j]
            vals.append(f"{statistics.mean(scores):.2f}" if scores else "n/a")
        out.append(f"| Mean {crit} (1 to 5) | " + " | ".join(vals) + " |")
    for key, label in (("factual_errors", "Factual errors found"), ("overstated", "Overstatements found")):
        out.append(
            f"| {label} | " + " | ".join(str(sum(len(j.get(key, [])) for j in judged[v].values())) for v in versions) + " |"
        )
    out.append(
        "| High-importance issues missed | "
        + " | ".join(
            str(sum(1 for j in judged[v].values() for m in j.get("missed_issues", []) if m.get("importance") == "high"))
            for v in versions
        )
        + " |"
    )
    out.append("")
    for v in versions:
        errs = [(reg, e) for reg, j in judged[v].items() for e in j.get("factual_errors", [])]
        if errs:
            out.append(f"Factual errors the judge found in **{v}**:")
            out.append("")
            out.extend(f'- {reg}: "{e.get("claim", "")}": {e.get("problem", "")}' for reg, e in errs)
            out.append("")
    return out


def section_labels(versions: list[str]) -> list[str]:
    labels = load_labels()
    if not labels:
        return ["## Hand labels", "", "Not available yet.", ""]
    companies = by_id()
    out = ["## Hand labels (ground truth)", ""]
    calls = Counter(lab["closerLook"] for lab in labels.values())
    secs = [lab.get("secondsSpent", 0) for lab in labels.values() if lab.get("secondsSpent")]
    out.append(
        f"{len(labels)} companies labelled: {calls['yes']} closer look, {calls['no']} not, {calls['unsure']} unsure. "
        + (f"Median reading time per record {statistics.median(secs) / 60:.1f} minutes." if secs else "")
    )
    out.append("")

    # Do the rules agree with the analyst?
    out.append("### Rules against the analyst")
    out.append("")
    out.append("| Company | Analyst | Rule red flags | Analyst's issues |")
    out.append("|---|---|---|---|")
    rule_any, rule_high = [], []
    missed_issue: Counter[str] = Counter()
    seen_issue: Counter[str] = Counter()
    for reg in LABEL_SAMPLE:
        if reg not in labels:
            continue
        lab = labels[reg]
        sheet = facts.build(companies[reg])
        codes = {f.code for f in sheet.red_flags}
        rule_any.append(("yes" if codes else "no", lab["closerLook"]))
        rule_high.append(("yes" if any(f.severity == "high" for f in sheet.flags) else "no", lab["closerLook"]))
        for issue in lab.get("issues", []):
            if issue in ISSUE_TO_FLAGS:
                seen_issue[issue] += 1
                if not codes & ISSUE_TO_FLAGS[issue]:
                    missed_issue[issue] += 1
        out.append(
            f"| {reg} | {lab['closerLook']} | {', '.join(sorted(codes)) or '-'} | {', '.join(lab.get('issues', [])) or '-'} |"
        )
    out.append("")
    out.append(f'- "Any red flag" agrees with the analyst\'s closer-look call on {_agreement(rule_any)}.')
    out.append(f'- "Any high-severity flag" agrees on {_agreement(rule_high)}.')
    if seen_issue:
        out.append(
            "- Issues the analyst ticked that no rule red flag covered: "
            + (", ".join(f"{k} ({missed_issue[k]} of {seen_issue[k]})" for k in seen_issue if missed_issue[k]) or "none")
        )
    out.append("")

    # Does each version carry the decision?
    out.append("### Summaries against the analyst")
    out.append("")
    out.append("| | " + " | ".join(versions) + " |")
    out.append("|---|" + "---:|" * len(versions))
    reader_row, judge_row, must_row, mustnot_row = [], [], [], []
    for v in versions:
        reader = _load(f"reader-{v}.json")
        judge = _load(f"judge-{v}.json")
        lab_check = _load(f"labels-{v}.json")
        reader_row.append(_agreement([(reader.get(r, {}).get("closer_look", ""), labels[r]["closerLook"]) for r in labels]))
        judge_row.append(_agreement([(judge.get(r, {}).get("closer_look", ""), labels[r]["closerLook"]) for r in labels]))
        points = [p for c in lab_check.values() for p in c.get("must_mention", [])]
        must_row.append(f"{sum(bool(p.get('covered')) for p in points)}/{len(points)}" if points else "n/a")
        mustnot_row.append(str(sum(bool(c.get("must_not_say_violated")) for c in lab_check.values())) if lab_check else "n/a")
    out.append("| Reader (summary only) reaches the analyst's call | " + " | ".join(reader_row) + " |")
    out.append("| Analyst's must-tell-me points covered | " + " | ".join(must_row) + " |")
    out.append("| Summaries that say what the analyst said they mustn't | " + " | ".join(mustnot_row) + " |")
    out.append("| Judge (full record) reaches the analyst's call | " + " | ".join(judge_row) + " |")
    out.append("")
    out.append(
        "The last row checks the judge itself: if it rarely agrees with the analyst, its scores above deserve little weight."
    )
    out.append("")
    return out


def main() -> None:
    versions = sys.argv[1:] or ["v1-baseline", "v2-facts-first"]
    lines = [
        "# Evaluation report",
        "",
        "Generated by `uv run python -m summariser.report " + " ".join(versions) + "`. Do not edit by hand.",
        "",
    ]
    lines += section_checks(versions)
    lines += section_judge(versions)
    lines += section_labels(versions)
    path: Path = EVAL / "REPORT.md"
    EVAL.mkdir(exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
