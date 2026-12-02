"""Turn a raw company record into a fact sheet: the facts and red flags a vetting analyst needs, computed in code.

The LLM in the facts-first version (v2) only writes these up. Deciding what counts as a red flag happens here, in
rules that can be read, tested and argued with, and every number the summary may quote is computed here too.

Severity means:
- high:   on its own, a reason to look closer before working with the company
- medium: a weakness the analyst should check
- low:    context worth knowing, not a red flag
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from summariser.data import AS_OF, Record

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# Thresholds, chosen from the spread of latest-year ratios across the 50 companies and common credit practice.
LEVERAGE_MEDIUM = 2.0  # total liabilities / equity
LEVERAGE_HIGH = 5.0
QUICK_RATIO_LOW = 0.8
INTEREST_COVER_LOW = 1.5
DSCR_LOW = 1.0
REVENUE_DROP = -0.20  # first year to latest year
RECENT_DAYS = 365  # "recent" director appointments and filings
NAME_CHANGE_DAYS = 730
FILING_LAG_MONTHS = 7  # Malaysian private companies circulate accounts within 6 months of year end, lodge 30 days later


@dataclass(frozen=True)
class Flag:
    code: str
    severity: str
    theme: str
    text: str


@dataclass
class FactSheet:
    registration_number: str
    name: str
    sections: dict[str, list[str]] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)

    @property
    def red_flags(self) -> list[Flag]:
        return [f for f in self.flags if f.severity in ("high", "medium")]

    def render(self) -> str:
        out = [f"# {self.name} ({self.registration_number})", f"Record as of {fmt_date(AS_OF)}.", ""]
        for title, lines in self.sections.items():
            out.append(f"## {title}")
            out.extend(f"- {line}" for line in lines)
            out.append("")
        out.append("## Red flags (computed by rules, most severe first)")
        reds = self.red_flags
        out.extend(f"- [{f.severity.upper()}] {f.text}" for f in reds) if reds else out.append("- None.")
        out.append("")
        out.append("## Context (not red flags)")
        lows = [f for f in self.flags if f.severity == "low"]
        out.extend(f"- {f.text}" for f in lows) if lows else out.append("- None.")
        return "\n".join(out)


# ---------- formatting ----------


def rm(v: float | None) -> str:
    if v is None:
        return "n/a"
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 100e6:
        return f"{sign}RM {a / 1e6:.0f}m"
    if a >= 1e6:
        return f"{sign}RM {a / 1e6:.1f}m"
    if a >= 1e3:
        return f"{sign}RM {a / 1e3:.0f}k"
    return f"{sign}RM {a:.0f}"


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def times(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}x"


def fmt_date(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d.day} {d:%b %Y}"


def month_year(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d:%b %Y}"


def months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def change(a: float, b: float) -> float | None:
    return None if not a else (b - a) / abs(a)


def signed_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:+.0f}%"


def _ratio(year: dict[str, Any], group: str, key: str) -> float | None:
    return (year["ratiosAndMetrics"].get(group) or {}).get(key)


# ---------- the fact sheet ----------


def build(record: Record, rev: int = 3) -> FactSheet:
    """`rev` selects the fact-sheet wording: 2 is what v2 was generated from (kept so its cached responses replay),
    3 spells out ownership and location more plainly after the v2 evaluation found summaries misreading them."""
    p = record["profile"]
    sheet = FactSheet(record["registrationNumber"], p["companyName"])
    flags: list[Flag] = []
    _profile(record, sheet, flags, rev)
    _people(record, sheet, flags, rev)
    _financials(record, sheet, flags)
    _litigation(record, sheet, flags)
    sheet.flags = sorted(flags, key=lambda f: SEVERITY_ORDER[f.severity])
    return sheet


def _profile(record: Record, sheet: FactSheet, flags: list[Flag], rev: int) -> None:
    p = record["profile"]
    inc = date.fromisoformat(p["incorporationDate"])
    age = (AS_OF - inc).days / 365.25
    lines = [
        f"{p['industry']}, {p['state']}. Business: {p['natureOfBusiness']}."
        if rev == 2
        else f"Industry: {p['industry']}. Registered in: {p['state']}. "
        f"Nature of business (as filed; any place named here may differ from the registered state): "
        f"{p['natureOfBusiness']}.",
        f"Status: {p['status']}. {p['companyType']}, incorporated {fmt_date(inc)} ({age:.0f} years before the record date).",
        f"Share capital {rm(p['shareCapital'])}.",
    ]
    for former in p["formerNames"]:
        changed = date.fromisoformat(former["changedOn"])
        lines.append(f"Formerly {former['name']}, renamed {fmt_date(changed)}.")
        if (AS_OF - changed).days <= NAME_CHANGE_DAYS:
            flags.append(Flag("name_change", "low", "identity", f"Renamed from {former['name']} on {fmt_date(changed)}."))
    if p["status"] != "Active":
        flags.append(Flag("status_not_active", "high", "insolvency", f"Company status is '{p['status']}'."))
    if age < 3:
        flags.append(Flag("young_company", "low", "identity", f"Young company: incorporated {fmt_date(inc)}."))
    sheet.sections["Profile"] = lines


def _people(record: Record, sheet: FactSheet, flags: list[Flag], rev: int) -> None:
    rel = record["relationships"]
    inc = date.fromisoformat(record["profile"]["incorporationDate"])
    directors = rel["directors"]
    appointed = {d["name"]: date.fromisoformat(d["appointedOn"]) for d in directors}
    recent = [d for d in directors if (AS_OF - appointed[d["name"]]).days <= RECENT_DAYS]
    lines = [
        f"{len(directors)} directors: "
        + "; ".join(f"{d['name']} ({d['designation']}, since {month_year(d['appointedOn'])})" for d in directors)
        + "."
    ]
    if recent:
        lines.append(
            f"{len(recent)} of {len(directors)} directors appointed in the 12 months to the record date: "
            + ", ".join(f"{d['name']} ({month_year(d['appointedOn'])})" for d in recent)
            + "."
        )
    holders = sorted(rel["shareholders"], key=lambda s: -s["percentage"])
    parts = []
    for s in holders:
        if s["type"] == "company":
            parts.append(
                f"{s['name']} {s['percentage']:g}% (a company, {s.get('registrationNumber', 'no reg. no.')}, "
                f"incorporated in {s.get('incorporatedIn', 'unknown')})"
            )
        else:
            role = "director" if s["name"] in appointed else "not a director"
            parts.append(f"{s['name']} {s['percentage']:g}% ({role})")
    lines.append("Shareholders: " + "; ".join(parts) + "." if parts else "No shareholders listed.")
    director_stake = sum(s["percentage"] for s in holders if s["name"] in appointed)
    if rev == 2:
        if holders and all(s["type"] == "individual" for s in holders):
            lines.append(f"Directors together hold {director_stake:.1f}%.")
    else:
        if holders:
            lines.append(f"Largest shareholder: {holders[0]['name']} ({holders[0]['percentage']:g}%).")
        holder_names = {s["name"] for s in holders}
        no_shares = [d["name"] for d in directors if d["name"] not in holder_names]
        if no_shares:
            lines.append("Directors holding no shares: " + ", ".join(no_shares) + ".")
        outsiders = [s["name"] for s in holders if s["type"] == "individual" and s["name"] not in appointed]
        if outsiders:
            lines.append("Shareholders who are not directors: " + ", ".join(outsiders) + ".")
    sheet.sections["Directors and shareholders"] = lines

    if holders:
        top = holders[0]
        if top["name"] in appointed and (AS_OF - appointed[top["name"]]).days <= RECENT_DAYS and top["percentage"] >= 25:
            flags.append(
                Flag(
                    "control_change",
                    "medium",
                    "ownership",
                    f"Largest shareholder {top['name']} ({top['percentage']:g}%) only became a director on "
                    f"{fmt_date(appointed[top['name']])}: a possible recent change of control.",
                )
            )
    company_age_days = (AS_OF - inc).days
    if len(directors) >= 2 and len(recent) * 2 >= len(directors) and company_age_days > 3 * 365:
        flags.append(
            Flag("board_turnover", "low", "ownership", f"{len(recent)} of {len(directors)} directors appointed in 2025.")
        )
    flags.extend(
        Flag(
            "corporate_parent",
            "low",
            "ownership",
            f"{s['percentage']:g}% held by {s['name']} ({s.get('registrationNumber')}); "
            "the people behind it are not in this record.",
        )
        for s in holders
        if s["type"] == "company" and s["percentage"] >= 50
    )


def _financials(record: Record, sheet: FactSheet, flags: list[Flag]) -> None:
    years = sorted(record["financials"]["years"], key=lambda y: y["financialYear"])
    if not years:
        sheet.sections["Financials"] = ["No financial statements on record."]
        flags.append(
            Flag(
                "no_financials",
                "medium",
                "data",
                "No financial statements on record: size, profitability and solvency can't be judged.",
            )
        )
        return

    first, last = years[0], years[-1]
    fs, ls = first["statements"], last["statements"]
    fy = f"FY{last['financialYear']}"
    last_end = date.fromisoformat(last["financialYearEnd"])
    lines = [
        f"{len(years)} year(s) of accounts, FY{first['financialYear']} to FY{last['financialYear']}; latest year ended "
        f"{fmt_date(last_end)} ({months_between(last_end, AS_OF)} months before the record date).",
        "Audit: " + "; ".join(f"FY{y['financialYear']} {y['audit']['firm']}, {y['audit']['opinion']}" for y in years) + ".",
    ]
    rows = [
        ("Revenue", "revenue"),
        ("Gross profit", "grossProfit"),
        ("Operating profit", "operatingProfit"),
        ("Profit after tax", "profitAfterTax"),
        ("Operating cash flow", "operatingCashFlow"),
        ("Cash", "cash"),
        ("Borrowings", "borrowings"),
        ("Total liabilities", "totalLiabilities"),
        ("Total equity", "totalEquity"),
    ]
    for label, key in rows:
        lines.append(f"{label}: " + ", ".join(f"FY{y['financialYear']} {rm(y['statements'][key])}" for y in years) + ".")
    if len(years) > 1:
        rev_chg = change(fs["revenue"], ls["revenue"])
        prev = years[-2]["statements"]
        lines.append(
            f"Revenue change FY{first['financialYear']} to {fy}: {signed_pct(rev_chg)}; "
            f"latest year on year: {signed_pct(change(prev['revenue'], ls['revenue']))}."
        )
    lines.append(
        f"{fy} ratios: gross margin {pct(_ratio(last, 'profitability', 'grossProfitMargin'))}, "
        f"net margin {pct(_ratio(last, 'profitability', 'netProfitMargin'))}, "
        f"quick ratio {times(_ratio(last, 'liquidityAndCashFlow', 'quickRatio'))}, "
        f"liabilities/equity {times(_ratio(last, 'capitalStructure', 'leverageRatio'))}, "
        f"interest cover {times(_ratio(last, 'capitalStructure', 'interestCoverageRatio'))}, "
        f"debt service cover {times(_ratio(last, 'capitalStructure', 'debtServiceCoverageRatio'))}, "
        f"days sales outstanding {_ratio(last, 'operationalEfficiency', 'daysSalesOutstanding') or 0:.0f}."
    )
    sheet.sections["Financials"] = lines

    # Audit opinions
    for y in years:
        op = y["audit"]["opinion"]
        later = [z for z in years if z["financialYear"] > y["financialYear"]]
        after = (
            f" Later years ({', '.join('FY' + str(z['financialYear']) for z in later)}) were unqualified."
            if later and all(z["audit"]["opinion"] == "Unqualified" for z in later)
            else ""
        )
        if op.startswith("Disclaimer"):
            flags.append(
                Flag(
                    "audit_disclaimer",
                    "high",
                    "audit",
                    f"The auditor ({y['audit']['firm']}) gave a disclaimer of opinion on the FY{y['financialYear']} "
                    f"accounts: it could not vouch for them.{after}",
                )
            )
        elif "going concern" in op.lower():
            flags.append(
                Flag(
                    "going_concern",
                    "high",
                    "audit",
                    f"The FY{y['financialYear']} audit flagged material uncertainty about the company continuing as a "
                    f"going concern.{after}",
                )
            )
        elif op != "Unqualified":
            flags.append(Flag("audit_other", "medium", "audit", f"FY{y['financialYear']} audit opinion: {op}."))

    # Solvency
    equity = ls["totalEquity"]
    if equity < 0:
        flags.append(
            Flag(
                "negative_equity",
                "high",
                "solvency",
                f"Negative equity of {rm(equity)} in {fy}: liabilities ({rm(ls['totalLiabilities'])}) exceed assets "
                f"({rm(ls['totalAssets'])}).",
            )
        )
    else:
        lev = _ratio(last, "capitalStructure", "leverageRatio")
        if lev is not None and lev > LEVERAGE_MEDIUM:
            flags.append(
                Flag(
                    "high_leverage",
                    "high" if lev > LEVERAGE_HIGH else "medium",
                    "solvency",
                    f"Liabilities are {lev:.1f}x equity in {fy} ({rm(ls['totalLiabilities'])} vs {rm(equity)}).",
                )
            )

    # Profitability and cash
    pat, ocf = ls["profitAfterTax"], ls["operatingCashFlow"]
    loss_years = [y for y in years if y["statements"]["profitAfterTax"] < 0]
    if pat < 0 or ocf < 0:
        bits = []
        if pat < 0:
            bits.append(f"a net loss of {rm(pat)} (net margin {pct(_ratio(last, 'profitability', 'netProfitMargin'))})")
        if ocf < 0:
            bits.append(f"negative operating cash flow of {rm(ocf)}")
        tail = f" Losses in {len(loss_years)} of {len(years)} years." if len(years) > 1 else ""
        flags.append(Flag("losses_cash", "medium", "profitability", f"{fy}: " + " and ".join(bits) + "." + tail))
    elif loss_years:
        flags.append(
            Flag(
                "recent_turnaround",
                "low",
                "profitability",
                f"Back in profit in {fy} ({rm(pat)}) after losses in "
                + ", ".join(f"FY{y['financialYear']} ({rm(y['statements']['profitAfterTax'])})" for y in loss_years)
                + ".",
            )
        )

    # Debt servicing, only when the company is profitable (a loss-maker's weak cover is already in losses_cash)
    if pat >= 0:
        ic = _ratio(last, "capitalStructure", "interestCoverageRatio")
        dscr = _ratio(last, "capitalStructure", "debtServiceCoverageRatio")
        weak = []
        if ic is not None and ls["interestExpense"] > 0 and ic < INTEREST_COVER_LOW:
            weak.append(f"operating profit covers interest only {ic:.2f}x")
        if dscr is not None and dscr < DSCR_LOW:
            weak.append(f"debt service cover is {dscr:.2f}x (below 1x: cash earnings don't cover interest and repayments)")
        if weak:
            flags.append(Flag("weak_debt_service", "medium", "solvency", f"{fy}: " + "; ".join(weak) + "."))

    # Liquidity
    qr = _ratio(last, "liquidityAndCashFlow", "quickRatio")
    if qr is not None and qr < QUICK_RATIO_LOW:
        flags.append(
            Flag(
                "low_liquidity",
                "medium",
                "liquidity",
                f"Quick ratio {qr:.2f} in {fy}: liquid assets cover only {qr * 100:.0f}% of current liabilities.",
            )
        )

    # Revenue trend
    if len(years) > 1:
        rev_chg = change(fs["revenue"], ls["revenue"])
        if rev_chg is not None and rev_chg <= REVENUE_DROP:
            flags.append(
                Flag(
                    "revenue_decline",
                    "medium",
                    "trend",
                    f"Revenue fell {abs(rev_chg) * 100:.0f}% from FY{first['financialYear']} to {fy} "
                    f"({rm(fs['revenue'])} to {rm(ls['revenue'])}).",
                )
            )

    # Data gaps
    if len(years) < 3:
        flags.append(Flag("short_history", "low", "data", f"Only {len(years)} year(s) of accounts on record."))
    next_due = date(last_end.year + 1, last_end.month, 1)
    if months_between(next_due, AS_OF) >= FILING_LAG_MONTHS:
        flags.append(
            Flag(
                "accounts_overdue",
                "low",
                "data",
                f"Latest accounts are for the year ended {fmt_date(last_end)}; accounts for the following year would "
                "normally have been filed by the record date.",
            )
        )


def _litigation(record: Record, sheet: FactSheet, flags: list[Flag]) -> None:
    cases = sorted(record["litigation"]["cases"], key=lambda c: c["filedOn"])
    if not cases:
        sheet.sections["Litigation"] = ["No court cases on record."]
        return
    against = [c for c in cases if c["role"] == "defendant"]
    by_company = [c for c in cases if c["role"] == "plaintiff"]
    lines = [f"{len(cases)} court cases: {len(against)} against the company (defendant), {len(by_company)} brought by it."]
    lines.extend(
        f"Against the company: {c['caseType']}, {c['court']}, filed {fmt_date(c['filedOn'])}, {c['status']}, "
        f"claim {rm(c['claimAmount'])}."
        for c in against
    )
    if by_company:
        statuses: dict[str, int] = {}
        for c in by_company:
            statuses[c["status"]] = statuses.get(c["status"], 0) + 1
        types = sorted({c["caseType"] for c in by_company})
        lines.append(
            f"Brought by the company: {len(by_company)} ({', '.join(types)}); "
            + ", ".join(f"{n} {s.lower()}" for s, n in statuses.items())
            + f"; total claimed {rm(sum(c['claimAmount'] for c in by_company))}."
        )
    sheet.sections["Litigation"] = lines

    years = sorted(record["financials"]["years"], key=lambda y: y["financialYear"])
    equity = years[-1]["statements"]["totalEquity"] if years else None

    wup = [c for c in against if c["caseType"] == "Winding-up petition"]
    wup_pending = [c for c in wup if c["status"] == "Pending"]
    wup_judged = [c for c in wup if c["status"] == "Judgment entered"]
    wup_closed = [c for c in wup if c["status"] not in ("Pending", "Judgment entered")]
    if wup_judged:
        # In this data a petition with judgment entered only appears at companies now being wound up: most likely
        # the winding-up order itself. Say so next to the status rather than as a separate flag.
        status = record["profile"]["status"]
        detail = "; ".join(f"filed {month_year(c['filedOn'])}, claim {rm(c['claimAmount'])}" for c in wup_judged)
        flags.append(
            Flag(
                "winding_up_petition_judged",
                "high",
                "insolvency",
                f"Judgment entered on {plural(len(wup_judged), 'winding-up petition')} against the company ({detail})"
                + (f", consistent with its status '{status}'." if status != "Active" else "."),
            )
        )
    if wup_pending:
        flags.append(
            Flag(
                "winding_up_petition_pending",
                "high",
                "insolvency",
                f"{plural(len(wup_pending), 'pending winding-up petition')} against the company (filed "
                + ", ".join(month_year(c["filedOn"]) for c in wup_pending)
                + f"; claims {rm(sum(c['claimAmount'] for c in wup_pending))}).",
            )
        )
    if wup_closed:
        flags.append(
            Flag(
                "winding_up_petition_past",
                "medium",
                "insolvency",
                f"{plural(len(wup_closed), 'earlier winding-up petition')} against the company ("
                + "; ".join(f"filed {month_year(c['filedOn'])}: {c['status'].lower()}" for c in wup_closed)
                + "): creditors have pressed for payment before.",
            )
        )

    # Other cases against the company, as one flag so the headline isn't crowded with litigation.
    others = [c for c in against if c["caseType"] != "Winding-up petition"]
    pending = [c for c in others if c["status"] == "Pending"]
    judged = [c for c in others if c["status"] == "Judgment entered"]
    if pending or judged or len(against) >= 3:
        recent = [c for c in against if (AS_OF - date.fromisoformat(c["filedOn"])).days <= RECENT_DAYS]
        bits = [
            f"Sued {plural(len(against), 'time')} since {against[0]['filedOn'][:4]} ({len(recent)} filed in 2025), "
            f"mostly {_most_common([c['caseType'].lower() for c in against])}"
        ]
        if pending:
            total = sum(c["claimAmount"] for c in pending)
            share = f", {total / equity * 100:.0f}% of FY{years[-1]['financialYear']} equity" if equity and equity > 0 else ""
            bits.append(f"{plural(len(pending), 'other case')} still pending, claims {rm(total)}{share}")
        if judged:
            bits.append(
                f"judgment entered in {plural(len(judged), 'case')} (claims {rm(sum(c['claimAmount'] for c in judged))}; "
                "the record doesn't say which side won)"
            )
        flags.append(Flag("litigation_against", "medium", "litigation", "; ".join(bits) + "."))
    if by_company and not against:
        flags.append(
            Flag(
                "plaintiff_only",
                "low",
                "litigation",
                f"All {len(by_company)} court cases were brought by the company (mostly "
                f"{_most_common([c['caseType'].lower() for c in by_company])}); none are against it.",
            )
        )


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _most_common(items: list[str]) -> str:
    # Ties break alphabetically, so the fact sheet (and the LLM cache key built from it) is the same on every run.
    return min(sorted(set(items)), key=lambda x: -items.count(x))


if __name__ == "__main__":
    import sys

    from summariser.data import by_id

    companies = by_id()
    for reg in sys.argv[1:] or ["SYN-000545"]:
        print(build(companies[reg]).render())
        print()
