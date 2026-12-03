"""
verifier.py  --  Phase 3, Idea B: gold-blind result verification
====================================================================

In production the system NEVER sees the gold SQL or gold answer -- it has to
decide "does this result look wrong?" using only: the question, the SQL that
ran, and the rows that came back. That is what every function here does.
(For evaluation we DO compare against gold separately, in self_correct.py --
but the verifier itself must stay blind, or the experiment would be cheating.)

Two kinds of signal:
  1. EXECUTION signal: the SQL crashed. Always suspicious, the error message
     IS the repair signal (e.g. "no such table: sng" tells the writer exactly
     what to fix).
  2. RESULT signal: the SQL ran fine but the shape of the result doesn't match
     what the question seems to be asking for. These are heuristics, not
     proof -- a flagged query might actually be correct, and a clean query
     might actually be wrong. They just raise/lower suspicion.

check(...) returns (suspicious: bool, reasons: list[str]).
"""

import re

SINGLE_VALUE_PATTERNS = [
    r"\bhow many\b", r"\bwhat is\b", r"\bwhat was\b", r"\bwhat's\b",
    r"\bwhich is\b", r"\bwho is\b", r"\bwho was\b", r"\bname the\b",
    r"\bgive the\b", r"\bcalculate the\b", r"\baverage\b", r"\btotal number\b",
    r"\bpercentage\b", r"\bratio\b",
]
MULTI_VALUE_PATTERNS = [
    r"\blist\b", r"\bwhich (schools|students|customers|users|records|rows|"
    r"singers|concerts|players|teams|cases|entries)\b", r"\ball\b.*\bthat\b",
    r"\bnames of\b", r"\bfind all\b",
]
NEGATIVE_UNLIKELY_WORDS = [r"\bcount\b", r"\btotal\b", r"\bnumber of\b",
                          r"\bage\b", r"\bprice\b", r"\bamount\b", r"\bquantity\b"]


def _matches_any(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def check(question: str, sql: str, rows, error: str):
    """
    question: the original NL question
    sql:      the SQL that was executed (already extracted, no markdown)
    rows:     list of result tuples, or None if execution failed
    error:    error string if execution failed, else None/""
    Returns (suspicious: bool, reasons: list[str])
    """
    reasons = []

    # --- signal 1: execution itself failed -------------------------------
    if error:
        return True, [f"execution_error: {error}"]

    if rows is None:
        return False, []  # nothing to check

    n = len(rows)

    # --- signal 2: zero rows back ----------------------------------------
    # A real "no results exist" case is legitimate, but it's still worth one
    # repair attempt, because an empty result from a wrong JOIN/filter is a
    # very common failure mode.
    if n == 0:
        reasons.append("zero_rows: query returned no rows")

    # --- signal 3: question sounds like it wants ONE value, got many -----
    if n > 1 and _matches_any(SINGLE_VALUE_PATTERNS, question) and " group by " not in sql.lower():
        reasons.append(f"row_count_mismatch: question looks like it wants a single "
                        f"value but got {n} rows")

    # --- signal 4: question sounds like it wants MANY rows, got exactly 1 -
    # (weaker signal -- a lot of "list the X with the highest Y" questions
    # legitimately return 1 row, so this only fires together with an
    # explicit plural cue AND no LIMIT/ORDER BY...LIMIT 1 pattern.)
    if (n == 1 and _matches_any(MULTI_VALUE_PATTERNS, question)
            and not re.search(r"\blimit\s+1\b", sql, re.I)):
        reasons.append("row_count_mismatch: question looks like it wants multiple "
                        "rows (e.g. 'list', 'which Xs') but got exactly 1")

    # --- signal 5: every returned value is NULL ---------------------------
    if n > 0 and all(v is None for row in rows for v in row):
        reasons.append("all_null: every value in the result is NULL")

    # --- signal 6: a single numeric result is negative where it shouldn't be
    if n == 1 and len(rows[0]) == 1:
        val = rows[0][0]
        if isinstance(val, (int, float)) and val < 0 and _matches_any(NEGATIVE_UNLIKELY_WORDS, question):
            reasons.append(f"negative_value: result is {val}, question implies a "
                           f"count/total/amount which shouldn't be negative")

    # --- signal 7: huge row count for a question that sounds aggregate ----
    if n > 1000 and _matches_any(SINGLE_VALUE_PATTERNS + [r"\btop\b", r"\bhighest\b", r"\blowest\b"], question):
        reasons.append(f"row_count_mismatch: {n} rows is unusually large for this "
                       f"kind of question; check for a missing aggregation or an "
                       f"unintended JOIN explosion")

    return (len(reasons) > 0), reasons
