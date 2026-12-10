#!/usr/bin/env python3
"""Convert an existing tool/audit log into ledger.json, deterministically (standard library only).

    python3 log_to_ledger.py LOG.json DATA.csv --groups HDF,TWF [--derived temp_gap=Process_temperature_K+Air_temperature_K] -o ledger.json

LOG.json (or LOG.jsonl, one object per line): a list of rows (or {"calls"/"computations"/"log": [...]}). No key names are
assumed: each top-level key is classified from its values across all rows. id = a one-word scalar unique on every row
(of several, one that mixes letters and digits such as "run_01", then a number, then a word; a timestamp last); args =
the dict/list holding the most data-header names; result = the dict holding the most decimal numbers (or a summary
string such as "t=8.08, p=0.0000"); error message = the string field non-null only on rows without a result; test = the
remaining string field present on every row with the most distinct values. The fields chosen are printed and stored
under "log_fields": check them. Columns are taken from "variables" if present, else from every string (or list of
strings) in the args that is a header name or an expression over header names ("hba1c > 8").

--groups lists label/target columns. Names are validated against the header (case-insensitive) and canonicalised. If omitted, the script
proposes candidates, writes the ledger with that guess, prints it loudly and exits with code 2.
Columns named in the log but absent from the data header are reported (a computation over a column the
data does not have cannot be reproduced).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys

COLUMN_KEYS = {"column", "columns", "col", "cols", "col_a", "col_b", "x", "y", "by", "value_column", "group_column",
               "variable", "variables", "feature", "features", "target", "outcome", "predictor", "predictors",
               "groupby", "group_by", "group", "var", "var_a", "var_b"}
FILTER_KEYS = {"conditions", "condition", "filter", "filters", "where", "query", "mask"}
_SUMMARY = re.compile(r"\w\s*=\s*-?\d")        # "t=8.08, p=0.03"
_STAMP = re.compile(r"\d{1,4}([-/:])\d{1,2}\1\d{1,4}")     # "2026-12-01T10:00:01", "10:00:01": a time, not a name
_EMPTY = (None, "", {}, [])


def _numbers(v, kinds=(int, float)):
    if isinstance(v, bool):
        return 0
    if isinstance(v, kinds):
        return 1
    if isinstance(v, dict):
        v = list(v.values())
    return sum(_numbers(x, kinds) for x in v) if isinstance(v, list) else 0


def _columns_in(s, canon):
    """The header names an argument string holds: itself, or the names in an expression such as "hba1c > 8"."""
    return [s] if s.lower() in canon else [t for t in dict.fromkeys(re.findall(r"\w+", s)) if t.lower() in canon]


def _container(v):
    """A dict or list; arguments may be logged as a JSON string."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return None
    return v if isinstance(v, (dict, list)) else None


def infer_roles(rows, canon):
    """Classify each top-level key of the log by its values: (id, args, result, error, test) keys, or None."""
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if k != "variables"]
    vals = {k: [r[k] for r in rows if r.get(k) not in (None, "")] for k in keys}
    n = len(rows)

    def stamp(k):
        return all(_STAMP.match(str(v)) for v in vals[k])

    def id_like(k):    # "run_01" before 7, 7 before "alpha", a timestamp last; of equals, the first key
        v = [str(x) for x in vals[k]]
        return (not stamp(k), all(re.search(r"\d", x) for x in v), all(re.search(r"[^\W\d_]", x) for x in v))

    def distinct(k):
        return len(set(map(str, vals[k])))
    # the id: one word on every row, not a column name, unique. A "c1"-like field that repeats on few rows is still the
    # id, so that main() can report the repeated ids instead of silently taking another field.
    ident = max((k for k in keys if len(vals[k]) == n and all(
        isinstance(v, (str, int)) and not isinstance(v, bool) and not re.search(r"\s", str(v)) for v in vals[k])
        and not all(str(v).lower() in canon for v in vals[k])
        and (distinct(k) == n or (all(id_like(k)) and 2 * distinct(k) > n))),
        key=lambda k: (id_like(k), distinct(k) == n), default=None)

    def score(k):    # (header names found, strings) in the key's containers
        cs = [c for c in map(_container, vals[k]) if c is not None]
        s = [x for c in cs for x in _strings(c)]
        return (sum(bool(_columns_in(x, canon)) for x in s), len(s), -sum(map(_numbers, cs)))
    cont = [k for k in keys if k != ident and any(_container(v) is not None for v in vals[k])]
    args = max((k for k in cont if score(k)[0]), key=score, default=None)

    def has_result(v):
        return _numbers(v) > 0 if isinstance(v, dict) else isinstance(v, str) and bool(_SUMMARY.search(v))

    def result_like(k):    # statistics are decimals in a dict; a count-only dict or a "t=8.08" string comes after
        d = [v for v in vals[k] if isinstance(v, dict)]
        return (sum(_numbers(v, float) for v in d), sum(map(_numbers, d)) > 0,
                sum(len(_SUMMARY.findall(v)) for v in vals[k] if isinstance(v, str)))
    rest = [k for k in keys if k not in (ident, args)]
    result = max(rest, key=result_like, default=None)
    if result is not None and not any(map(has_result, vals[result])):
        result = None
    if args is None:    # no field names a column: the arguments are the other field that holds strings
        args = max((k for k in cont if k != result and score(k)[1]), key=score, default=None)
    failed = [r.get(result) in _EMPTY for r in rows]
    rest = [k for k in rest if k not in (result, args) and all(isinstance(v, str) for v in vals[k])]
    # an error message is non-null only on rows without a result
    given = {k: [r.get(k) not in (None, "") for r in rows] for k in rest}
    err = [k for k in rest if vals[k] and all(f for f, g in zip(failed, given[k]) if g)]
    error = max(err, key=lambda k: sum(f and g for f, g in zip(failed, given[k])), default=None)
    names = [k for k in rest if k != error and vals[k] and not stamp(k) and not all(v.lower() in canon for v in vals[k])]

    def test_like(k):    # on every row; not a sentence per row; not a status (one value per outcome, ok or failed);
        d = len(set(vals[k]))                                    # repeated across rows; then the most distinct values
        by_state = {(f, r[k]) for f, r in zip(failed, rows) if r.get(k) not in (None, "")}
        status = len(by_state) == len({f for f, _ in by_state}) == len({v for _, v in by_state}) == 2
        return (len(vals[k]) == n, not (d == n and any(re.search(r"\s", v) for v in vals[k])), not status, 1 < d < n, d)
    test = max(names, key=test_like, default=None)
    return ident, args, result, error, test


def _strings(v):
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    if isinstance(v, dict):
        return [s for x in v.values() for s in _strings(x)]
    return []


def read_header(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header:
            raise SystemExit(f"ERROR: {path} is empty or has no header row")
        rows = list(r)
    return header, rows


def id_columns(header, rows):
    """Columns whose values are unique on every row, with no gaps, and integers or non-numeric strings."""
    out = []
    for j, h in enumerate(header):
        vals = [row[j].strip() if j < len(row) else "" for row in rows]
        if vals and "" not in vals and len(set(vals)) == len(vals) and all(
                re.fullmatch(r"-?\d+", v) or not _isnum(v) for v in vals):
            out.append(h)
    return out


def propose_groups(header, rows):
    out = []
    for j, h in enumerate(header):
        vals = {row[j] for row in rows if j < len(row) and row[j] != ""}
        numeric = all(_isnum(v) for v in vals)
        if len(vals) == 2 or (not numeric and len(vals) <= 10):
            out.append(h)
    return out


def _isnum(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def convert(log, header, groups, derived, ids=()):
    rows = [r for r in log if isinstance(r, dict)] if isinstance(log, list) else log
    if isinstance(log, dict):
        rows = next((log[k] for k in ("calls", "computations", "log", "rows") if k in log), None)
        if rows is None:     # a single JSONL line parses as one row
            rows = [log] if any(isinstance(v, dict) for v in log.values()) else []
        rows = [r for r in rows if isinstance(r, dict)]
    canon = {h.lower(): h for h in list(header) + list(derived)}
    k_id, k_args, k_result, k_error, k_test = infer_roles(rows, canon)
    comps, unknown = [], set()
    for i, row in enumerate(rows):
        cid = row.get(k_id)
        cid = f"row{i + 1}" if cid is None or cid == "" else cid     # an id of 0 is a real id
        args = _container(row.get(k_args)) or {}
        if row.get("variables"):
            variables = ([x.strip() for x in row["variables"].split(",") if x.strip()]
                         if isinstance(row["variables"], str) else _strings(row["variables"]))
        else:
            if isinstance(args, dict):    # filter values ("conditions": {"fault_class": "IDV4"}) are not columns used
                scan = {k: v for k, v in args.items() if str(k).lower() not in FILTER_KEYS}
            else:
                scan = args
            variables = []
            for s in _strings(scan):
                cols = _columns_in(s, canon)
                variables += cols if cols == [s] else [c for c in cols if c.lower() not in map(str.lower, variables)]
            # also keep unknown strings under column-like argument keys, to report them (not filter values)
            if isinstance(args, dict):
                variables += [s for k, v in args.items() if str(k).lower() in COLUMN_KEYS for s in _strings(v)
                              if s not in variables and " " not in s and len(s) < 64 and not _isnum(s)]
        variables = [canon.get(v.lower(), v) for v in variables]
        unknown |= {v for v in variables if v not in header and v not in derived}
        result = row.get(k_result) if row.get(k_result) not in (None, "") else None
        comps.append({"id": str(cid), "test": str(row.get(k_test) or ""), "variables": variables, "args": args,
                      "result": result, "error": (row.get(k_error) or "no result") if result in _EMPTY else None})
    cols = [h for h in header if h not in groups]
    fields = {"id": k_id, "test": k_test, "args": k_args, "result": k_result, "error": k_error}
    return {"columns": cols, "group_columns": groups, "derived": derived, "id_columns": ids, "log_fields": fields,
            "computations": comps}, sorted(unknown)


def read_log(path):
    """A JSON file (list, or object with calls/computations/log/rows) or JSONL (one object per line)."""
    with open(path) as f:
        text = f.read()
    try:
        return json.loads(text)
    except ValueError:
        rows = []
        for n, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise SystemExit(f"ERROR: {path} line {n} is not valid JSON ({e}); expected JSON or JSONL")
        return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tool log -> ledger.json")
    ap.add_argument("log")
    ap.add_argument("data", help="the dataset CSV (header and all rows are read; up to 5000 rows for group detection)")
    ap.add_argument("--groups", help="comma-separated label/target columns")
    ap.add_argument("--derived", action="append", default=[],
                    help="name=src1+src2 for a feature built from other columns (repeatable)")
    ap.add_argument("-o", "--out", default="ledger.json")
    a = ap.parse_args(argv)
    header, sample = read_header(a.data)
    derived = {}
    for d in a.derived:
        if "=" not in d:
            print(f"ERROR: --derived {d!r} must look like name=src1+src2", file=sys.stderr)
            return 1
        name, srcs = d.split("=", 1)
        derived[name.strip()] = [s.strip() for s in srcs.replace(",", "+").split("+") if s.strip()]
    if a.groups:
        wanted = [g.strip() for g in a.groups.split(",") if g.strip()]
        lower = {h.lower(): h for h in header}
        bad = [g for g in wanted if g.lower() not in lower]
        if bad:
            print(f"ERROR: --groups names not in the data header: {bad}. Header: {header}", file=sys.stderr)
            return 1
        groups = [lower[g.lower()] for g in wanted]
    else:
        groups = propose_groups(header, sample[:5000])
    log = read_log(a.log)
    ledger, unknown = convert(log, header, groups, derived, id_columns(header, sample))
    n_comp = len(ledger["computations"])
    ids = [c["id"] for c in ledger["computations"]]
    seen: set = set()
    dups = sorted({i for i in ids if i in seen or seen.add(i)})
    if dups:
        print(f"ERROR: the log repeats computation ids {dups[:10]}; a claim citing one cannot be resolved. "
              "Give each call a unique id (e.g. prefix the session). Nothing written.", file=sys.stderr)
        return 1
    if n_comp == 0:
        print(f"ERROR: 0 computations found in {a.log}. Expected a JSON list, a {{\"calls\"|\"computations\"|"
              "\"log\"|\"rows\": [...]} object, or JSONL with one object per line. Nothing written.", file=sys.stderr)
        return 1
    with open(a.out, "w") as f:
        json.dump(ledger, f, indent=2)
    no_result = [c["id"] for c in ledger["computations"] if c["result"] is None and c["error"] == "no result"]
    print(f"wrote {a.out}: {n_comp} computations, {len(ledger['columns'])} columns, groups {groups}")
    print(f"log fields read as {ledger['log_fields']}; identifier columns {ledger['id_columns']}. Check both: a "
          "wrong guess weakens the audit.")
    if ledger["log_fields"]["id"] is None:
        print("WARNING: no log field is unique on every row, so the computations are numbered row1, row2, ... "
              "If the log has an id field, it repeats an id: give each call a unique id and convert again.")
    if no_result:
        print(f"WARNING: {len(no_result)} computation(s) have no result; claims citing "
              f"them will be ERRORED: {no_result[:10]}")
    if unknown:
        print(f"WARNING: the log names columns not in the data: {unknown}. Declare derived features with "
              "--derived, or treat those computations as not reproducible.")
    if not a.groups:
        print("\n" + "!" * 72 + f"\n!! NO --groups GIVEN. Proposed label/target columns (a GUESS): {groups}\n"
              "!! The ledger was written with this guess; group columns are excluded from the variable check,\n"
              "!! so a wrong guess silently weakens the audit. Confirm the list and rerun with --groups.\n"
              "!! Exiting with code 2.\n" + "!" * 72, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
