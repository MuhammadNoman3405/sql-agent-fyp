"""
self_correct.py  --  Phase 3: the self-correction loop (core contribution)
=============================================================================

Same question -> SQL -> execute flow as baseline.py, but now when the result
looks wrong (verifier.py flags it, or the SQL crashed), the error/suspicion
is fed back to the model and it gets another try. Up to --max-attempts tries
per question.

Research design, important:
  - The verifier NEVER sees the gold SQL or gold answer (see verifier.py).
    Gold is only used here, AFTER the loop, purely to SCORE the final answer.
    This matches how the system would behave for real in production.
  - Every attempt is logged, so ONE run produces the whole "accuracy vs
    attempts allowed" curve: for budget b in 0..max_attempts, take each
    question's result at min(b, attempts_used-1) and recompute accuracy.
    No need to re-run the experiment per budget value.

Usage (run from the repo root) -- same sample as baseline.py (same seed!)
---------------------------------------------------------------------------
  # clean schema, up to 3 repair attempts
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3

  # THE key experiment: does self-correction help MORE on messy schemas?
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3 --level 2

  # compare across all 4 messiness levels (run once per level)
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3 --level 0
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3 --level 1
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3 --level 2
  python src\\eval\\self_correct.py --dataset bird --n 100 --max-attempts 3 --level 3

After any run, print the accuracy-vs-budget curve for an EXISTING results file
without re-running anything:
  python src\\eval\\self_correct.py --curve-only results\\self_correct_bird_qwen2-5-coder-14b_L0_maxA3_n100_s42.jsonl
"""

import argparse
import json
import random
import re
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import baseline as bl
import verifier as vf

RESULTS_DIR = Path("results")

REPAIR_SYSTEM_PROMPT = (
    "You are an expert SQLite query writer fixing your own previous mistake. "
    "You will see the database schema, the question, your previous SQL attempt(s), "
    "and why each one was flagged as likely wrong. "
    "Write ONE corrected SQLite SELECT query. "
    "Output only the SQL. No explanation, no comments, no markdown."
)


def build_repair_prompt(schema: str, question: str, evidence: str, history: list) -> str:
    parts = [f"### SQLite database schema\n{schema}"]
    if evidence:
        parts.append(f"### Hint\n{evidence}")
    parts.append(f"### Question\n{question}")
    for i, h in enumerate(history, 1):
        parts.append(f"### Previous attempt {i} (REJECTED)\nSQL:\n{h['sql']}\n\nWhy it was flagged:\n" +
                     "\n".join(f"- {r}" for r in h["reasons"]))
    parts.append("### Corrected SQL query")
    return "\n\n".join(parts)


def ask_ollama_repair(model: str, user_prompt: str, num_ctx: int, timeout: int = 900) -> str:
    """Same as bl.ask_ollama but with the repair-specific system prompt."""
    import urllib.request
    payload = {
        "model": model, "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},
        "messages": [
            {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{bl.OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]


def score_against_gold(clean_db, gold_sql, pred_db, pred_sql):
    gold_rows, gold_err = bl.run_query(clean_db, gold_sql)
    if gold_err:
        return None, None  # excluded
    pred_rows, pred_err = bl.run_query(pred_db, pred_sql)
    if pred_err:
        status = "exec_error"
    elif set(map(tuple, pred_rows)) == set(map(tuple, gold_rows)):
        status = "correct"
    else:
        status = "wrong_result"
    return status, (None if pred_rows is None else len(pred_rows))


def run_one_question(args, ex, gold_key, clean_db, pred_db):
    question, evidence = ex["question"], ("" if (args.no_evidence or args.dataset != "bird") else (ex.get("evidence") or ""))
    schema = bl.get_schema_text(pred_db)
    gold_sql = ex[gold_key]

    history = []       # [{"sql":..., "reasons":[...]}]
    attempts_log = []  # one entry per attempt, for the accuracy-vs-budget curve
    total_seconds = 0.0

    for attempt in range(args.max_attempts + 1):
        t0 = time.time()
        if args.mock == "gold":
            raw = gold_sql
        elif args.mock == "bad":
            raw = "SELECT 1"
        elif args.mock == "fix_on_2nd":
            raw = gold_sql if attempt >= 1 else "SELECT 1"
        else:
            prompt = (bl.build_user_prompt(schema, question, evidence) if attempt == 0
                      else build_repair_prompt(schema, question, evidence, history))
            try:
                raw = (bl.ask_ollama(args.model, prompt, args.num_ctx) if attempt == 0
                       else ask_ollama_repair(args.model, prompt, args.num_ctx))
            except urllib.error.URLError as e:
                sys.exit(f"\nLost connection to Ollama: {e}\nRerun the same command to resume.")
        pred_sql = bl.extract_sql(raw)
        gen_seconds = time.time() - t0
        total_seconds += gen_seconds

        pred_rows, pred_err = bl.run_query(pred_db, pred_sql)
        suspicious, reasons = vf.check(question, pred_sql, pred_rows, pred_err)
        status, n_rows = score_against_gold(clean_db, gold_sql, pred_db, pred_sql)

        attempts_log.append({
            "attempt": attempt, "sql": pred_sql, "suspicious": suspicious,
            "reasons": reasons, "status": status, "seconds": round(gen_seconds, 2),
        })

        if not suspicious or attempt == args.max_attempts:
            break
        history.append({"sql": pred_sql, "reasons": reasons})

    return attempts_log, round(total_seconds, 2)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Phase 3: self-correction loop.")
    ap.add_argument("--dataset", choices=["bird", "spider"], default="bird")
    ap.add_argument("--model", default="qwen2.5-coder:14b")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42, help="MUST match baseline.py's seed to be comparable")
    ap.add_argument("--level", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--max-attempts", type=int, default=3, help="extra tries AFTER the first (0 = baseline, no repair)")
    ap.add_argument("--only-db", nargs="+")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--mock", choices=["gold", "bad", "fix_on_2nd"],
                    help="fix_on_2nd: wrong on attempt 0, gold SQL from attempt 1 onward (tests that repair helps)")
    ap.add_argument("--curve-only", help="skip the run, just print the accuracy-vs-budget curve for an existing file")
    args = ap.parse_args()

    if args.curve_only:
        print_curve(bl.load_records(Path(args.curve_only)), args.max_attempts)
        return

    dev_file, dbs = bl.locate_dataset(args.dataset)
    dev = json.loads(dev_file.read_text(encoding="utf-8"))
    gold_key = "SQL" if args.dataset == "bird" else "query"

    candidates = [i for i, ex in enumerate(dev)
                  if ex["db_id"] in dbs and (not args.only_db or ex["db_id"] in args.only_db)]
    if not candidates:
        sys.exit("No runnable questions found.")
    picked = sorted(random.Random(args.seed).sample(candidates, min(args.n, len(candidates))))

    if not args.mock:
        bl.ollama_preflight(args.model)

    model_tag = re.sub(r"[^A-Za-z0-9]+", "-", args.model).strip("-") if not args.mock else "mock-" + args.mock
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"self_correct_{args.dataset}_{model_tag}_L{args.level}_maxA{args.max_attempts}_n{len(picked)}_s{args.seed}"
    if args.only_db:
        stem += "_" + "-".join(args.only_db)
    jsonl_path = RESULTS_DIR / f"{stem}.jsonl"
    summary_path = RESULTS_DIR / f"{stem}_summary.json"

    records = bl.load_records(jsonl_path)
    done = {r["idx"] for r in records}
    print(f"dataset={args.dataset}  model={model_tag}  level={args.level}  max_attempts={args.max_attempts}  "
          f"questions={len(picked)}  already done={len(done)}")
    print(f"results file: {jsonl_path}\n")

    with open(jsonl_path, "a", encoding="utf-8") as out:
        for i, idx in enumerate(picked, 1):
            if idx in done:
                continue
            ex = dev[idx]
            db_id = ex["db_id"]
            clean_db = dbs[db_id]
            pred_db = clean_db if args.level == 0 else bl.degraded_path(args.dataset, db_id, args.level)
            if not pred_db.exists():
                print(f"[{i}/{len(picked)}] {db_id}: SKIPPED (no level-{args.level} copy)")
                continue

            attempts_log, total_seconds = run_one_question(args, ex, gold_key, clean_db, pred_db)
            if attempts_log[0]["status"] is None:
                print(f"[{i}/{len(picked)}] {db_id}: gold query failed - excluded")
                continue

            final = attempts_log[-1]
            rec = {
                "idx": idx, "question_id": ex.get("question_id", idx), "db_id": db_id,
                "difficulty": ex.get("difficulty", "all"), "question": ex["question"],
                "gold_sql": ex[gold_key],
                "pred_sql": final["sql"], "status": final["status"], "error": None,
                "attempts": attempts_log, "num_attempts": len(attempts_log),
                "was_repaired": len(attempts_log) > 1,
                "seconds": total_seconds,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            mark = {"correct": "OK   ", "wrong_result": "WRONG", "exec_error": "ERROR"}[final["status"]]
            tries = f"{len(attempts_log)} try" if len(attempts_log) == 1 else f"{len(attempts_log)} tries"
            print(f"[{i}/{len(picked)}] {db_id:<24} {mark}  ({tries}, {total_seconds:.1f}s)")

    all_records = bl.load_records(jsonl_path)
    summarize(all_records, summary_path,
              {"dataset": args.dataset, "model": model_tag, "level": args.level,
               "max_attempts": args.max_attempts, "seed": args.seed})
    print_curve(all_records, args.max_attempts)


def status_at_budget(rec, budget):
    """What would the status have been if we'd allowed at most `budget` repair attempts?"""
    idx = min(budget, len(rec["attempts"]) - 1)
    return rec["attempts"][idx]["status"]


def print_curve(records, max_attempts):
    if not records:
        print("No results to show a curve for.")
        return
    print("\n" + "=" * 62)
    print(" ACCURACY vs REPAIR ATTEMPTS ALLOWED  (one run, computed for every budget)")
    print("=" * 62)
    print(f" {'budget':>6} | {'accuracy':>9} | {'avg extra LLM calls/question':>29}")
    for b in range(max_attempts + 1):
        statuses = [status_at_budget(r, b) for r in records]
        correct = sum(1 for s in statuses if s == "correct")
        avg_calls = sum(min(b, r["num_attempts"] - 1) for r in records) / len(records)
        print(f" {b:>6} | {100*correct/len(records):>8.1f}% | {avg_calls:>29.2f}")
    print("=" * 62)
    repaired = [r for r in records if r["was_repaired"]]
    if repaired:
        fixed = sum(1 for r in repaired if r["attempts"][0]["status"] != "correct" and r["status"] == "correct")
        broke = sum(1 for r in repaired if r["attempts"][0]["status"] == "correct" and r["status"] != "correct")
        print(f" questions where repair was triggered : {len(repaired)}/{len(records)}")
        print(f"   -> repair FIXED a wrong attempt-0   : {fixed}")
        print(f"   -> repair BROKE a correct attempt-0 : {broke}  (should be rare -- a red flag if not)")


def summarize(records, out_path, meta):
    total = len(records)
    final_statuses = [r["status"] for r in records]
    correct = final_statuses.count("correct")
    wrong = final_statuses.count("wrong_result")
    errs = final_statuses.count("exec_error")
    avg_attempts = sum(r["num_attempts"] for r in records) / total
    repaired = sum(1 for r in records if r["was_repaired"])

    print("\n" + "=" * 62)
    print(f" SELF-CORRECTION RESULT   {meta['dataset']}  model={meta['model']}  "
          f"level={meta['level']}  max_attempts={meta['max_attempts']}")
    print("=" * 62)
    print(f" questions scored      : {total}")
    print(f" FINAL EXECUTION ACC.  : {correct}/{total} = {100*correct/total:.1f}%")
    print(f" wrong but ran fine    : {wrong}  ({100*wrong/total:.1f}%)")
    print(f" SQL still crashed     : {errs}  ({100*errs/total:.1f}%)")
    print(f" avg attempts/question : {avg_attempts:.2f}")
    print(f" questions repaired    : {repaired}/{total} ({100*repaired/total:.1f}%)")
    print("=" * 62)

    summary = {**meta, "scored": total, "correct": correct,
               "execution_accuracy": round(correct/total, 4),
               "wrong_result": wrong, "exec_error": errs,
               "avg_attempts": round(avg_attempts, 3),
               "repaired_questions": repaired,
               "budget_curve": {
                   b: round(sum(1 for r in records if status_at_budget(r, b) == "correct") / total, 4)
                   for b in range(meta["max_attempts"] + 1)
               }}
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f" summary saved -> {out_path}")


if __name__ == "__main__":
    main()
