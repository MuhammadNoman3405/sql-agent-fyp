"""
degrade_schema.py  --  Schema Degradation Corpus Builder
=========================================================

Takes a CLEAN SQLite database (from Spider or BIRD) and produces a MESSY
copy of it: same data, same structure, but ugly names like real company
databases have ("singer" -> "tbl_sng", "Birth_Year" -> "sng_brth_yr").

Why this matters for the paper
------------------------------
Because the DATA is identical and only the NAMES change, the correct answer to
every benchmark question stays the same. So:

    gold SQL  -> run on the ORIGINAL clean DB   -> gold result rows
    agent SQL -> run on the DEGRADED messy DB   -> predicted result rows
    compare rows                                 -> execution accuracy

That lets us measure accuracy as a function of "messiness level" -- which
nobody has isolated as a variable before.

Messiness levels
----------------
  0  clean      : exact copy (control group)
  1  mild       : column names abbreviated        (customer_name -> cust_nm)
  2  moderate   : level 1 + table names get 'tbl_' + abbreviation, columns get
                  a table-code prefix, and FOREIGN KEY constraints are dropped
  3  severe     : level 2 + aggressive vowel-dropping + random noise suffixes
                  (_2, _v2, _old ...)

Usage (run from the repo root)
------------------------------
  # one Spider database, moderate mess
  python scripts/degrade_schema.py --source spider --db concert_singer --level 2

  # one BIRD database, all levels 1-3
  python scripts/degrade_schema.py --source bird --db california_schools --level 1 2 3

  # several databases at once
  python scripts/degrade_schema.py --source spider --db concert_singer pets_1 --level 1 2 3

  # any SQLite file directly
  python scripts/degrade_schema.py --db-path some.sqlite --level 2

Output
------
  data/degraded/<source>/<db_id>/level<k>/<db_id>.sqlite
  data/degraded/<source>/<db_id>/level<k>/mapping.json   (original -> messy names + messiness score)

Only the Python standard library is used. Nothing to pip install.
"""

import argparse
import difflib
import json
import random
import re
import shutil
import sqlite3
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Where the datasets live (matches the folders created in Phase 0)
# --------------------------------------------------------------------------
SOURCES = {
    "spider": "data/spider/spider/spider_data/spider_data/database/{db}/{db}.sqlite",
    "bird": "data/bird/bird/dev/dev_20240627/dev_databases/dev_databases/{db}/{db}.sqlite",
}
OUTPUT_ROOT = Path("data/degraded")

# --------------------------------------------------------------------------
# Abbreviation dictionary: how real developers shorten words
# --------------------------------------------------------------------------
ABBR = {
    "customer": "cust", "customers": "custs", "client": "clnt", "account": "acct",
    "address": "addr", "amount": "amt", "average": "avg", "balance": "bal",
    "birth": "brth", "category": "cat", "city": "cty", "code": "cd",
    "company": "co", "count": "cnt", "country": "ctry", "created": "crt",
    "creation": "crt", "date": "dt", "department": "dept", "description": "desc",
    "employee": "emp", "employees": "emps", "end": "end", "first": "fst",
    "id": "id", "identifier": "id", "information": "info", "invoice": "inv",
    "last": "lst", "location": "loc", "manager": "mgr", "maximum": "max",
    "message": "msg", "minimum": "min", "modified": "mod", "month": "mth",
    "name": "nm", "number": "no", "order": "ord", "orders": "ords",
    "organization": "org", "payment": "pmt", "percent": "pct", "phone": "ph",
    "price": "prc", "product": "prod", "products": "prods", "quantity": "qty",
    "record": "rec", "reference": "ref", "region": "rgn", "registration": "reg",
    "salary": "sal", "school": "sch", "score": "scr", "start": "strt",
    "status": "sts", "student": "stu", "students": "stus", "supplier": "supp",
    "telephone": "tel", "total": "tot", "transaction": "txn", "type": "typ",
    "update": "upd", "updated": "upd", "value": "val", "year": "yr",
    "county": "cnty", "district": "dist", "enrollment": "enrl", "free": "fr",
    "meal": "ml", "charter": "chrtr", "funding": "fund", "singer": "sng",
    "concert": "cncrt", "stadium": "stdm", "capacity": "cap", "course": "crs",
    "courses": "crss", "teacher": "tchr", "address": "addr",
}

NOISE_SUFFIXES = ["_2", "_1", "_x", "_old", "_v2", "_tmp", "_new"]
VOWELS = set("aeiou")


def find_db(source: str, db: str):
    """Find <db>/<db>.sqlite anywhere under data/<source>/ (folder nesting differs per unzip tool)."""
    default = Path(SOURCES[source].format(db=db))
    if default.exists():
        return default
    root = Path("data") / source
    for hit in root.rglob(f"{db}.sqlite"):
        if hit.parent.name == db:
            return hit
    return default  # not found; caller reports it


# --------------------------------------------------------------------------
# Name helpers
# --------------------------------------------------------------------------
def tokenize(name: str):
    """'Birth_Year', 'birthYear', 'Free Meal Count (K-12)' -> lowercase word tokens."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)  # camelCase -> camel Case
    tokens = re.split(r"[^A-Za-z0-9]+", name)
    return [t.lower() for t in tokens if t]


def drop_vowels(tok: str) -> str:
    """'student' -> 'stdnt' (keeps the first letter, drops later vowels)."""
    if len(tok) <= 3:
        return tok
    out = tok[0] + "".join(c for c in tok[1:] if c not in VOWELS)
    return out if len(out) >= 2 else tok


def abbreviate_token(tok: str, level: int, rng: random.Random) -> str:
    if tok.isdigit():
        return tok
    if tok in ABBR:
        short = ABBR[tok]
        # severe level: even the known abbreviations get squeezed further
        if level >= 3 and len(short) > 3:
            return drop_vowels(short)
        return short
    if len(tok) <= 3:
        return tok
    if level >= 3:
        return drop_vowels(tok)
    # levels 1-2: shorten long unknown words some of the time
    if len(tok) > 5 and rng.random() < 0.6:
        return drop_vowels(tok)
    return tok


def abbreviate_name(name: str, level: int, rng: random.Random) -> str:
    toks = tokenize(name) or ["x"]
    return "_".join(abbreviate_token(t, level, rng) for t in toks)


def table_code(table: str) -> str:
    """Short code used as column prefix, e.g. 'singer_in_concert' -> 'sng'."""
    toks = tokenize(table) or ["x"]
    first = ABBR.get(toks[0], drop_vowels(toks[0]))
    return first[:3]


def unique(name: str, taken: set) -> str:
    if name not in taken:
        return name
    i = 2
    while f"{name}{i}" in taken:
        i += 1
    return f"{name}{i}"


def q(identifier: str) -> str:
    """Quote an SQL identifier safely."""
    return '"' + identifier.replace('"', '""') + '"'


# --------------------------------------------------------------------------
# Reading the clean schema
# --------------------------------------------------------------------------
def read_schema(conn: sqlite3.Connection):
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    schema = {}
    for t in tables:
        cols = conn.execute(f"PRAGMA table_info({q(t)})").fetchall()
        # (cid, name, type, notnull, dflt_value, pk)
        fks = conn.execute(f"PRAGMA foreign_key_list({q(t)})").fetchall()
        # (id, seq, table, from, to, on_update, on_delete, match)
        schema[t] = {"columns": cols, "fks": fks}
    return schema


# --------------------------------------------------------------------------
# Building the name mapping
# --------------------------------------------------------------------------
def build_mapping(schema: dict, level: int, seed: int) -> dict:
    mapping = {}
    taken_tables = set()

    for t in schema:
        if level == 0:
            new_t = t
        else:
            rng = random.Random(f"{seed}:{t}")
            base = abbreviate_name(t, level, rng)
            if level >= 2:
                base = "tbl_" + base
            if level >= 3 and rng.random() < 0.4:
                base += rng.choice(NOISE_SUFFIXES)
            new_t = unique(base, taken_tables)
        taken_tables.add(new_t)

        col_map = {}
        taken_cols = set()
        for cid, cname, *_ in schema[t]["columns"]:
            if level == 0:
                new_c = cname
            else:
                rng = random.Random(f"{seed}:{t}:{cname}")
                base = abbreviate_name(cname, level, rng)
                if level >= 2:
                    base = f"{table_code(t)}_{base}"
                if level >= 3 and rng.random() < 0.4:
                    base += rng.choice(NOISE_SUFFIXES)
                new_c = unique(base, taken_cols)
            taken_cols.add(new_c)
            col_map[cname] = new_c

        mapping[t] = {"new_name": new_t, "columns": col_map}
    return mapping


def messiness_score(mapping: dict) -> float:
    """
    0.0 = names unchanged, 1.0 = names share nothing with the originals.
    Average of (1 - text similarity) over all table and column names.
    """
    scores = []
    for t, info in mapping.items():
        scores.append(1 - difflib.SequenceMatcher(None, t.lower(), info["new_name"].lower()).ratio())
        for old, new in info["columns"].items():
            scores.append(1 - difflib.SequenceMatcher(None, old.lower(), new.lower()).ratio())
    return round(sum(scores) / len(scores), 4) if scores else 0.0


# --------------------------------------------------------------------------
# Building the degraded database
# --------------------------------------------------------------------------
def create_table_sql(t: str, schema: dict, mapping: dict, keep_fks: bool) -> str:
    info = schema[t]
    cmap = mapping[t]["columns"]
    lines = []
    pk_cols = sorted([c for c in info["columns"] if c[5] > 0], key=lambda c: c[5])

    for cid, cname, ctype, notnull, dflt, pk in info["columns"]:
        line = f"{q(cmap[cname])} {ctype or ''}".rstrip()
        if notnull:
            line += " NOT NULL"
        if dflt is not None:
            line += f" DEFAULT {dflt}"
        # single-column primary key inline
        if len(pk_cols) == 1 and pk:
            line += " PRIMARY KEY"
        lines.append(line)

    if len(pk_cols) > 1:
        lines.append("PRIMARY KEY (" + ", ".join(q(cmap[c[1]]) for c in pk_cols) + ")")

    if keep_fks:
        by_id = {}
        for fk in info["fks"]:
            by_id.setdefault(fk[0], []).append(fk)
        for fk_id, parts in by_id.items():
            parts.sort(key=lambda p: p[1])
            ref_table = parts[0][2]
            if ref_table not in mapping:
                continue
            rmap = mapping[ref_table]["columns"]
            from_cols, to_cols = [], []
            for p in parts:
                if p[3] not in cmap:
                    continue
                from_cols.append(q(cmap[p[3]]))
                if p[4] is not None and p[4] in rmap:
                    to_cols.append(q(rmap[p[4]]))
            if not from_cols:
                continue
            clause = f"FOREIGN KEY ({', '.join(from_cols)}) REFERENCES {q(mapping[ref_table]['new_name'])}"
            if len(to_cols) == len(from_cols):
                clause += f" ({', '.join(to_cols)})"
            lines.append(clause)

    return f"CREATE TABLE {q(mapping[t]['new_name'])} (\n  " + ",\n  ".join(lines) + "\n)"


def degrade(src_path: Path, out_dir: Path, db_id: str, level: int, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_db = out_dir / f"{db_id}.sqlite"
    if out_db.exists():
        out_db.unlink()

    src = sqlite3.connect(f"file:{src_path.as_posix()}?mode=ro", uri=True)
    schema = read_schema(src)
    src.close()

    mapping = build_mapping(schema, level, seed)
    keep_fks = level <= 1  # level >= 2 drops foreign keys

    # uri=True lets us ATTACH the clean source database in read-only mode
    dst = sqlite3.connect(out_db, uri=True)
    dst.execute(f"ATTACH DATABASE 'file:{src_path.as_posix()}?mode=ro' AS src")

    for t in schema:
        dst.execute(create_table_sql(t, schema, mapping, keep_fks))

    row_counts = {}
    for t in schema:
        new_t = mapping[t]["new_name"]
        old_cols = ", ".join(q(c[1]) for c in schema[t]["columns"])
        new_cols = ", ".join(q(mapping[t]["columns"][c[1]]) for c in schema[t]["columns"])
        dst.execute(
            f"INSERT INTO main.{q(new_t)} ({new_cols}) SELECT {old_cols} FROM src.{q(t)}"
        )
        row_counts[t] = dst.execute(f"SELECT COUNT(*) FROM main.{q(new_t)}").fetchone()[0]
    dst.commit()

    # ---- verification: every table must have the same number of rows ----
    for t in schema:
        orig = dst.execute(f"SELECT COUNT(*) FROM src.{q(t)}").fetchone()[0]
        if orig != row_counts[t]:
            raise RuntimeError(f"Row count mismatch in {t}: {orig} vs {row_counts[t]}")
    dst.execute("DETACH DATABASE src")
    dst.close()

    result = {
        "db_id": db_id,
        "level": level,
        "seed": seed,
        "messiness_score": messiness_score(mapping),
        "foreign_keys_kept": keep_fks,
        "num_tables": len(schema),
        "num_columns": sum(len(s["columns"]) for s in schema.values()),
        "row_counts": row_counts,
        "tables": mapping,
    }
    with open(out_dir / "mapping.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def preview(result: dict, max_tables: int = 3, max_cols: int = 4):
    print(f"    messiness score: {result['messiness_score']}   "
          f"tables: {result['num_tables']}   columns: {result['num_columns']}   "
          f"foreign keys kept: {result['foreign_keys_kept']}")
    for i, (old_t, info) in enumerate(result["tables"].items()):
        if i >= max_tables:
            print("    ...")
            break
        print(f"    {old_t}  ->  {info['new_name']}")
        for j, (oc, nc) in enumerate(info["columns"].items()):
            if j >= max_cols:
                print("        ...")
                break
            print(f"        {oc}  ->  {nc}")


def main():
    p = argparse.ArgumentParser(description="Build messy versions of clean SQLite databases.")
    p.add_argument("--source", choices=list(SOURCES), help="spider or bird")
    p.add_argument("--db", nargs="+", help="database id(s), e.g. concert_singer")
    p.add_argument("--db-path", help="path to any .sqlite file (instead of --source/--db)")
    p.add_argument("--level", nargs="+", type=int, default=[1, 2, 3], choices=[0, 1, 2, 3],
                   help="messiness level(s), default: 1 2 3")
    p.add_argument("--seed", type=int, default=42, help="random seed (same seed = same result)")
    args = p.parse_args()

    jobs = []  # (source_label, db_id, path)
    if args.db_path:
        path = Path(args.db_path)
        jobs.append(("custom", path.stem, path))
    elif args.source and args.db:
        for db in args.db:
            jobs.append((args.source, db, find_db(args.source, db)))
    else:
        p.error("give either --db-path, or --source together with --db")

    for source, db_id, path in jobs:
        if not path.exists():
            print(f"[SKIP] {db_id}: not found under data/{source}/. Check with:  dir /s /b data\\{source}\\{db_id}.sqlite")
            continue
        for level in args.level:
            out_dir = OUTPUT_ROOT / source / db_id / f"level{level}"
            print(f"[{source}] {db_id}  level {level}")
            try:
                result = degrade(path, out_dir, db_id, level, args.seed)
            except Exception as e:  # keep going with the other databases
                print(f"    FAILED: {e}")
                continue
            preview(result)
            print(f"    saved -> {out_dir / (db_id + '.sqlite')}")

    print("\nDone.")


if __name__ == "__main__":
    main()
