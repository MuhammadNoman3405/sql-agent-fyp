"""
show_results.py  --  look inside a baseline run
================================================

Prints, for each question: status, the question, the gold SQL, the model's SQL,
and the error message (if the SQL crashed). This is how you find out WHY the
model fails -- always read the failures before changing anything.

Usage (from the repo root):
  python scripts\\show_results.py                    # newest results file, all failures
  python scripts\\show_results.py --status exec_error
  python scripts\\show_results.py --status wrong_result --limit 5
  python scripts\\show_results.py --file results\\baseline_bird_qwen2-5-coder-3b_L0_n5_s42_california_schools.jsonl
  python scripts\\show_results.py --status all       # include correct ones too
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="a results .jsonl file (default: the newest one in results/)")
    ap.add_argument("--status", default="failures",
                    choices=["failures", "exec_error", "wrong_result", "correct", "all"])
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    if args.file:
        path = Path(args.file)
    else:
        files = sorted(Path("results").glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            sys.exit("No results/*.jsonl files found. Run baseline.py first.")
        path = files[-1]
    if not path.exists():
        sys.exit(f"File not found: {path}")

    records = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"file: {path}")
    print("counts:", dict(Counter(r["status"] for r in records)))

    if args.status == "failures":
        shown = [r for r in records if r["status"] != "correct"]
    elif args.status == "all":
        shown = records
    else:
        shown = [r for r in records if r["status"] == args.status]

    for r in shown[: args.limit]:
        print("\n" + "-" * 78)
        print(f"[{r['status'].upper()}]  db={r['db_id']}  difficulty={r['difficulty']}  ({r['seconds']}s)")
        print(f"QUESTION : {r['question']}")
        print(f"GOLD SQL : {r['gold_sql']}")
        print(f"MODEL SQL: {r['pred_sql']!r}")
        if r.get("error"):
            print(f"ERROR    : {r['error']}")
        elif r["status"] == "wrong_result":
            print(f"ROWS     : model returned {r['pred_num_rows']} rows, gold has {r['gold_num_rows']}")

    if len(shown) > args.limit:
        print(f"\n... {len(shown) - args.limit} more (use --limit N)")


if __name__ == "__main__":
    main()
