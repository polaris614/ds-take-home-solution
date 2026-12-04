"""Generate one version of the summaries.

    uv run python -m summariser.generate v2-facts-first            # all 50 companies
    uv run python -m summariser.generate v1-baseline --ids SYN-000545 SYN-001389
    uv run python -m summariser.generate v2-facts-first --offline  # rebuild from saved responses only

Writes summaries/<version>.jsonl for the viewer and runs/<version>.json with the model, token use and the cache key of
every response, so each summary can be traced back to the exact request that produced it.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from summariser import llm
from summariser.checks import repair_feedback
from summariser.data import RUNS, SUMMARIES, load_companies
from summariser.prompts import REPAIR_TASK, VERSIONS


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:markdown|md)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", choices=sorted(VERSIONS))
    parser.add_argument("--ids", nargs="*", help="only these registration numbers")
    parser.add_argument("--model", help="override the version's model")
    parser.add_argument("--sample", type=int, default=0, help="repeat index, for measuring run-to-run variation")
    parser.add_argument("--offline", action="store_true", help="use saved responses only; never call the model")
    parser.add_argument("--workers", type=int, default=4, help="parallel requests (keep within the API's rate limit)")
    args = parser.parse_args()

    spec = VERSIONS[args.version]
    model = args.model or spec["model"]
    companies = load_companies()
    if args.ids:
        companies = [c for c in companies if c["registrationNumber"] in set(args.ids)]

    out_name = args.version if args.sample == 0 else f"{args.version}.s{args.sample}"
    out_path = SUMMARIES / f"{out_name}.jsonl"
    draft_path = SUMMARIES / f"{out_name}-draft.jsonl"
    existing = _read(out_path)  # keep summaries for companies not in this run

    manifest_path = RUNS / f"{out_name}.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"responses": {}}
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "cached": 0}

    def call(company: dict) -> tuple[list[llm.Reply], list[str]]:
        """Draft the summary; for versions with a repair step, send the checks' findings back once."""
        messages = spec["messages"](company)
        draft = llm.chat(messages, model, sample=args.sample, offline=args.offline)
        if not spec.get("repair"):
            return [draft], []
        problems = repair_feedback(clean(draft.text), company)
        if not problems:
            return [draft], []
        follow_up = [
            *messages,
            {"role": "assistant", "content": draft.text},
            {"role": "user", "content": REPAIR_TASK.format(problems="\n".join(f"- {p}" for p in problems))},
        ]
        return [draft, llm.chat(follow_up, model, sample=args.sample, offline=args.offline)], problems

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(call, companies))

    for i, (company, (replies, problems)) in enumerate(zip(companies, results, strict=True), start=1):
        reg = company["registrationNumber"]
        final = replies[-1]
        existing[reg] = clean(final.text)
        manifest["responses"][reg] = {
            "cache_keys": [r.key for r in replies],
            "model": final.model,
            "usage": [r.usage for r in replies],
            "repair_problems": problems,
        }
        for reply in replies:
            totals["calls"] += 1
            totals["cached"] += reply.cached
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                totals[k] += int(reply.usage.get(k) or 0)
        words = len(existing[reg].split())
        tag = f" repaired ({len(problems)} problems)" if problems else ""
        print(f"[{i}/{len(companies)}] {reg} {words} words{tag}{' (cached)' if final.cached else ''}")

    order = [c["registrationNumber"] for c in load_companies()]
    SUMMARIES.mkdir(exist_ok=True)
    if spec.get("repair"):  # keep the first drafts too, so the repair step can be measured
        drafts = _read(draft_path)
        drafts.update({c["registrationNumber"]: clean(r[0].text) for c, (r, _) in zip(companies, results, strict=True)})
        _write(draft_path, drafts, order)
    _write(out_path, existing, order)
    manifest.update({"version": args.version, "model": model, "sample": args.sample, "last_run": totals})
    RUNS.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Wrote {out_path.relative_to(SUMMARIES.parent)}: {totals}")


def _read(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return {row["registrationNumber"]: row["summary"] for row in rows}


def _write(path: Path, summaries: dict[str, str], order: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for reg in order:
            if reg in summaries:
                f.write(json.dumps({"registrationNumber": reg, "summary": summaries[reg]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
