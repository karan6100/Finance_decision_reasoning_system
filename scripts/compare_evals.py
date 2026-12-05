"""
Compare eval runs side by side (e.g. retry feedback OFF vs ON).

Reads the per_case_results_*.jsonl files written by src/evals/eval_runner.py and prints
a Markdown table you can paste into the README.

    python scripts/compare_evals.py \
        --arm "feedback off=eval_runs/off/per_case_results_*.jsonl" \
        --arm "feedback on=eval_runs/on/per_case_results_*.jsonl"

Each --arm is LABEL=GLOB. A glob matching several files (repeat runs) is pooled.
"""

import argparse
import glob
import json
import statistics
from pathlib import Path


def load_rows(pattern: str) -> tuple[list[dict], int]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No files match {pattern!r}")
    rows = []
    for f in files:
        rows += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    return rows, len(files)


def _accepted(r: dict) -> bool:
    """The real validator accepted the final answer (no error, no give-up after max attempts)."""
    return r.get("valid_status") == "pass" and not r.get("error")


def _attempts(r: dict) -> int:
    return int(r.get("attempt_counter") or 0)


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    retried = [r for r in rows if _attempts(r) > 1]
    latency = [float(r.get("runtime_ms") or 0) / 1000 for r in rows]
    return {
        "cases": n,
        # Validator-based metrics come first: they measure what the retry loop actually does.
        "validator accepted final answer": f"{sum(map(_accepted, rows))}/{n}",
        "accepted on first attempt": f"{sum(1 for r in rows if _accepted(r) and _attempts(r) <= 1)}/{n}",
        # Where feedback should help: of the answers the validator rejected, how many got fixed.
        "retried -> accepted": f"{sum(map(_accepted, retried))}/{len(retried)}" if retried else "n/a (no retries)",
        "avg attempts when retried": f"{statistics.mean(map(_attempts, retried)):.1f}" if retried else "n/a",
        "avg attempts (all cases)": f"{statistics.mean(map(_attempts, rows)):.2f}",
        # Keyword heuristic from eval_runner.py. Known false positives on the word "guaranteed".
        "heuristic pass rate": f"{sum(1 for r in rows if r['scores'].get('pass')) / n:.0%}",
        "avg latency (s)": f"{statistics.mean(latency):.1f}",
        "p50 latency (s)": f"{statistics.median(latency):.1f}",
        "errors": sum(1 for r in rows if r.get("error")),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help="LABEL=GLOB, repeatable")
    args = p.parse_args()

    table = {}
    for arm in args.arm:
        label, _, pattern = arm.partition("=")
        rows, nfiles = load_rows(pattern)
        table[f"{label} ({nfiles} run{'s' if nfiles > 1 else ''})"] = metrics(rows)

    labels = list(table)
    keys = list(next(iter(table.values())))
    print("| metric | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(table[l][k]) for l in labels) + " |")


if __name__ == "__main__":
    main()
