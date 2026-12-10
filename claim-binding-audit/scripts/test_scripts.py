#!/usr/bin/env python3
"""Regression tests for the audit, the guard and the ledger. Run: python3 test_scripts.py (or pytest).
The ledger tests need pandas and scipy and are skipped without them."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import binding_audit as ba  # noqa: E402
from guard import BindingGuard  # noqa: E402

LEDGER = {"columns": ["Torque_Nm", "Tool_wear_min"], "group_columns": ["HDF", "Machine_type"], "computations": [
    {"id": "t1", "test": "welch_ttest", "variables": ["Torque_Nm", "HDF"],
     "args": {"column": "Torque_Nm", "group_column": "HDF"},
     "result": {"t": 8.1, "p": 1e-9, "mean_a": 50.6, "mean_b": 39.5, "group_a": "1", "group_b": "0"}},
    {"id": "c1", "test": "pearson_correlation", "variables": ["Torque_Nm", "Tool_wear_min"],
     "args": {"col_a": "Torque_Nm", "col_b": "Tool_wear_min"}, "result": {"r": -0.4, "p": 1e-9}},
    {"id": "f1", "test": "fisher_exact", "variables": ["HDF", "Machine_type"],
     "args": {"col_a": "HDF", "col_b": "Machine_type"}, "result": {"odds_ratio": 3.0, "p": 0.002}},
    {"id": "a1", "test": "anova", "variables": ["Torque_Nm", "Machine_type"],
     "args": {"value_column": "Torque_Nm", "group_column": "Machine_type", "omnibus": True},
     "result": {"F": 4.0, "p": 0.01, "k": 3}},
    {"id": 7, "test": "pearson_correlation", "variables": ["Torque_Nm", "Tool_wear_min"],
     "args": {"col_a": "Torque_Nm", "col_b": "Tool_wear_min"},
     "result": {"r": -0.4, "p": 1e-9, "mean_Torque_Nm": 40.0, "mean_Tool_wear_min": 108.0}},
    {"id": "c2", "test": "pearson_correlation", "variables": ["Torque_Nm", "Tool_wear_min"],
     "result": {"r": 0.4, "p": 1e-9}},
    {"id": "f2", "test": "fisher_exact", "args": {}, "result": {"odds_ratio": 3.0, "p": 0.002}},
    {"id": "s1", "test": "compare_groups", "args": {"column": "Torque_Nm", "group_column": "HDF"},
     "result": {"statistic": 5.3, "pvalue": 1e-7}},
    {"id": "m1", "test": "compare", "args": {"column": "Torque_Nm"},
     "result": {"t": 2.1, "p": 0.03, "mean_treatment": 56.0, "mean_control": 50.0}},
]}
COMPS, _ = ba.index_computations(LEDGER)


def verdict(text, cid, **kw):
    r = ba.audit_claim({"text": text, "cites": cid, **kw}, LEDGER, COMPS, strict=True)
    return r["verdict"], r["flags"]


def flagged(flags, name):
    return any(f.startswith(name) for f in flags)


def test_direction():
    assert verdict("Torque_Nm is higher in HDF failures (t = 8.1, p < 0.001)", "t1")[0] == "CLEAN"
    assert verdict("Torque_Nm is lower in HDF failures (t = 8.1, p < 0.001)", "t1")[0] == "SIGN_MISMATCH"
    assert verdict("Torque_Nm is lower in non-HDF machines than in HDF failures", "t1")[0] == "CLEAN"
    # a frequency claim is not a statement about group means
    v, f = verdict("Machines with higher Torque_Nm have fewer HDF failures", "t1")
    assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (v, f)
    # a bound on p is not a direction or a frequency
    v, f = verdict("Torque_Nm is higher in HDF failures (p less than 0.001)", "t1")
    assert v == "CLEAN" and not flagged(f, "DIRECTION_UNCHECKED"), (v, f)
    # an unnamed test statistic and no group means: the direction is unchecked
    assert flagged(verdict("Torque_Nm is higher in HDF failures (p < 0.001)", "s1")[1], "DIRECTION_UNCHECKED")
    # mean_<level> keys are group means even when the record names no group column
    assert verdict("Torque_Nm is lower in the treatment group (t = 2.1, p = 0.03)", "m1")[0] == "SIGN_MISMATCH"


def test_stated_p_zero():  # "p = 0.0000" is printed output: read as p < 0.001
    assert verdict("Torque_Nm and Tool_wear_min are correlated (r = -0.4, p = 0.0000)", "c1")[0] == "CLEAN"


def test_label_vs_label():  # a claim naming only label columns is checked against them
    v, f = verdict("HDF is associated with Machine_type (Fisher p = 0.002)", "f1")
    assert v == "CLEAN" and not flagged(f, "VARIABLE_CHECK_DISENGAGED"), (v, f)
    assert BindingGuard(LEDGER["columns"], LEDGER["group_columns"])._verdict(
        ba.audit_claim({"text": "HDF is associated with Machine_type (p = 0.002)", "cites": "f1"},
                       LEDGER, COMPS, strict=True)) == "CLEAN"
    # a record without columns leaves the claim unchecked; it is not a mismatch
    r = ba.audit_claim({"text": "HDF is associated with Machine_type (p = 0.002)", "cites": "f2"}, LEDGER, COMPS)
    assert r["verdict"] == "CLEAN" and flagged(r["flags"], "VARIABLE_CHECK_DISENGAGED"), r


def test_word_only_correlation_sign():  # direction words against the recorded sign of r
    v, f = verdict("Higher Torque_Nm goes with higher Tool_wear_min", "c1")
    assert flagged(f, "DIRECTION_CHECK"), f
    assert not flagged(verdict("Higher Torque_Nm goes with lower Tool_wear_min", "c1")[1], "DIRECTION_CHECK")
    # r > 0: "lower with lower" agrees, one "down" word does not, and a stated r settles the sign
    assert not flagged(verdict("Lower Torque_Nm goes with lower Tool_wear_min", "c2")[1], "DIRECTION_CHECK")
    assert flagged(verdict("Tool_wear_min decreases with Torque_Nm", "c2")[1], "DIRECTION_CHECK")
    assert not flagged(verdict("Torque_Nm and Tool_wear_min are correlated (r = 0.4), less so in old machines",
                               "c2")[1], "DIRECTION_CHECK")


def test_ids():  # integer ids resolve; duplicate ids are flagged
    assert verdict("Torque_Nm and Tool_wear_min are inversely correlated (r = -0.4)", 7)[0] == "CLEAN"
    led = dict(LEDGER, computations=LEDGER["computations"] + [dict(LEDGER["computations"][0], id="c1")])
    rep = ba.run(led, [{"text": "Torque_Nm and Tool_wear_min are correlated (r = -0.4)", "cites": "c1"}])
    assert flagged(rep["claims"][0]["flags"], "DUPLICATE_ID")


def test_incidental_frequency_words():  # "likely", "common" elsewhere in the sentence do not hide a direction
    v, f = verdict("Torque_Nm is likely higher in HDF failures (t = 8.1, p < 0.001)", "t1")
    assert v == "CLEAN" and not flagged(f, "DIRECTION_UNCHECKED"), (v, f)
    assert verdict("Torque_Nm is lower in HDF failures, a common pattern (t = 8.1)", "t1")[0] == "SIGN_MISMATCH"
    v, f = verdict("HDF failures are less likely when Torque_Nm is higher", "t1")
    assert flagged(f, "DIRECTION_UNCHECKED"), (v, f)


def test_omnibus_levels_unknown():
    led = dict(LEDGER, computations=[dict(LEDGER["computations"][3], id="a0", result={"F": 4.0, "p": 0.01})])
    cm, _ = ba.index_computations(led)
    r = ba.audit_claim({"text": "Torque_Nm is highest in Machine_type L", "cites": "a0"}, led, cm, strict=True)
    assert r["verdict"] == "GROUP_MISMATCH", r
    assert verdict("Among older machines, Torque_Nm differs by Machine_type (p = 0.01)", "a1")[0] == "CLEAN"


def test_omnibus_wording():  # a bound on p is not a comparative claim
    assert verdict("Torque_Nm differs by Machine_type (p less than 0.05)", "a1")[0] == "CLEAN"
    assert verdict("Torque_Nm is higher in some Machine_type levels than others", "a1")[0] == "GROUP_MISMATCH"


def test_correlation_with_means_not_two_groups():  # column means in a correlation record are not group means
    v, f = verdict("Tool_wear_min is lower when Torque_Nm is higher (r = -0.4)", 7)
    assert v == "CLEAN" and not flagged(f, "DIRECTION_UNCHECKED"), (v, f)


def test_text_none():  # a claim without text does not crash the audit
    assert ba.audit_claim({"text": None, "cites": "t1"}, LEDGER, COMPS)["verdict"] == "CLEAN"


def test_cli_rejects_unknown_claims_key():  # {"findings": [...]} is not a claims file
    with tempfile.TemporaryDirectory() as d:
        lp, cp = os.path.join(d, "l.json"), os.path.join(d, "c.json")
        json.dump(LEDGER, open(lp, "w"))
        json.dump({"findings": [{"text": "x", "cites": "t1"}]}, open(cp, "w"))
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "binding_audit.py"), lp, cp], capture_output=True)
        assert r.returncode == 1, r


def test_guard():  # JSON-string arguments, a row without columns, and the exit
    g = BindingGuard(["Torque_Nm", "Tool_wear_min"], ["HDF"])
    t = g.record("ttest", '{"column": "Torque_Nm", "group_column": "HDF", "group_a": 1, "group_b": 0}',
                 {"t": 8.1, "p": 1e-9})
    good = {"id": "k1", "text": "Torque_Nm is higher in HDF failures (t = 8.1, p < 0.001)", "cites": t}
    bad = {"id": "k2", "text": "Torque_Nm is lower in HDF failures (t = 8.1, p < 0.001)", "cites": t}
    assert g.check([good])["accepted"] and not g.check([bad])["accepted"]
    e = g.record("correlation", {}, {"r": 0.4, "p": 0.001})
    res = g.check([{"id": "k3", "text": "Torque_Nm and Tool_wear_min are correlated (r = 0.4)", "cites": e}])
    assert "records no subject column" in res["messages"][0] and ".." not in res["messages"][0], res["messages"]
    assert g.finalize([bad])["withdrawn"] == ["k2"]


def test_ledger():  # rate() skips missing outcomes; a Fisher zero cell stays valid JSON; cite() keeps p's digits
    try:
        import pandas as pd
    except ImportError:
        print("skip test_ledger: pandas not installed")
        return
    from ledger import Ledger
    df = pd.DataFrame({"x": [1, 1, 0, 0, 1, 0] * 5, "y": [1, 1, 0, 0, None, 0] * 5, "g": [1, 1, 0, 0, 0, 0] * 5})
    L = Ledger(df, group_columns=["g"])
    r = L.get(L.rate("y"))["result"]
    assert r["n"] == 25 and abs(r["proportion"] - 10 / 25) < 1e-9, r
    json.dumps(L.get(L.fisher("x", "g"))["result"], allow_nan=False)      # zero cell: no Infinity
    L.computations.append({"id": "p1", "test": "x", "args": {}, "result": {"p": 0.04996}, "error": None})
    assert "p = 0.04996" in L.cite("p1"), L.cite("p1")
    c = L.custom("ratio", ["x", "y"], lambda: 0.5)                       # a bare value is stored and cited
    assert L.get(c)["result"] == {"value": 0.5} and "ratio (x, y): value = 0.5" in L.cite(c), L.cite(c)
    L2 = Ledger(pd.DataFrame({"pid": ["a", "b", "c"], "k": [1, 2, 3], "z": [0.1, 0.2, 0.3], "w": [1, 1, 2]}))
    assert L2.to_dict()["id_columns"] == ["pid", "k"], L2.to_dict()["id_columns"]


def _audit(ledger, text, cites):
    comps, _ = ba.index_computations(ledger)
    r = ba.audit_claim({"text": text, "cites": cites}, ledger, comps, strict=True)
    return r["verdict"], r["flags"]


def test_proportion_record_direction():  # per-level proportions feed the direction check; frequency words are the direction
    rec = lambda d: {"id": "r1", "test": "p", "variables": ["fu", "y"], "args": {"group": "fu", "target": "y"}, "result": d}  # noqa: E731
    two = {"0": {"n": 1475, "events": 239, "rate": 0.162}, "1": {"n": 1525, "events": 153, "rate": 0.100}}
    led = {"columns": ["age"], "group_columns": ["fu", "y"],
           "aliases": {"fu": ["7-day follow-up"], "y": ["readmitted"]}, "computations": [rec(two)]}
    assert _audit(led, "Patients with a 7-day follow-up are more likely to be readmitted", "r1")[0] == "SIGN_MISMATCH"
    assert _audit(led, "Patients with a 7-day follow-up are less likely to be readmitted", "r1")[0] == "CLEAN"
    # the outcome is a label column too: named alone, it is not read as the group (both claims are true)
    for text in ("Patients who missed their visit are more likely to be readmitted",
                 "Patients seen late are more likely to be readmitted"):
        v, f = _audit(led, text, "r1")
        assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (text, v, f)
    one = dict(led, computations=[dict(rec(two), variables=["age", "y"])])     # the grouping is not a label column
    v, f = _audit(one, "Patients aged 70 or less are less likely to be readmitted", "r1")
    assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (v, f)
    three = {"home": {"n": 2098, "rate": 0.114}, "rehab": {"n": 304, "rate": 0.112}, "snf": {"n": 598, "rate": 0.199}}
    led = {"columns": ["age"], "group_columns": ["dc", "y"], "computations": [rec(three)]}
    assert _audit(led, "SNF discharges are readmitted less often than home discharges", "r1")[0] == "SIGN_MISMATCH"
    assert _audit(led, "SNF discharges are readmitted more often than home discharges", "r1")[0] == "CLEAN"
    v, f = _audit(led, "Readmission is more frequent in some discharge groups", "r1")
    assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (v, f)


def test_proportion_record_wording():  # negation, "rate is higher", and a count of events against a proportion record
    rec = lambda d: {"id": "r1", "test": "p", "variables": ["dc", "y"], "args": {"group": "dc", "target": "y"}, "result": d}  # noqa: E731
    two = {"0": {"n": 1475, "events": 239, "rate": 0.162}, "1": {"n": 1525, "events": 153, "rate": 0.100}}
    led = {"columns": ["age"], "group_columns": ["dc", "y"],
           "aliases": {"dc": ["7-day follow-up"], "y": ["readmitted", "readmission"]}, "computations": [rec(two)]}
    for text in ("Patients with a 7-day follow-up are not more likely to be readmitted",       # a negated frequency word
                 "Readmission is no more common with a 7-day follow-up"):
        v, f = _audit(led, text, "r1")
        assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (text, v, f)
    # the record holds the rate, so "rate is higher" is a direction to check
    assert _audit(led, "The readmission rate is higher with a 7-day follow-up", "r1")[0] == "SIGN_MISMATCH"
    assert _audit(led, "Patients with a 7-day follow-up have a lower readmission risk", "r1")[0] == "CLEAN"
    # "fewer readmissions" counts events: snf has fewer events (119 < 239) and the higher rate, so it stays unchecked
    sizes = {"home": {"n": 2098, "events": 239, "rate": 0.114}, "snf": {"n": 598, "events": 119, "rate": 0.199}}
    led = {"columns": ["age"], "group_columns": ["dc", "y"], "computations": [rec(sizes)]}
    v, f = _audit(led, "SNF discharges had fewer readmissions than home discharges", "r1")
    assert v == "CLEAN" and flagged(f, "DIRECTION_UNCHECKED"), (v, f)
    assert _audit(led, "SNF discharges are less likely to be readmitted than home discharges", "r1")[0] == "SIGN_MISMATCH"


def test_id_column_needs_exact_name():  # an identifier binds only by its exact name, never by a plural or paraphrase
    led = {"columns": ["patient_id", "age"], "group_columns": ["y"], "id_columns": ["patient_id"],
           "computations": [{"id": "c1", "test": "pearson_correlation", "variables": ["age", "y"],
                             "result": {"r": 0.3, "p": 0.001}}]}
    assert _audit(led, "392 of 3,000 patients were readmitted; age tracks readmission (r = 0.3)", "c1")[0] == "CLEAN"
    assert _audit(dict(led, id_columns=[]), "392 of 3,000 patients were readmitted (r = 0.3)", "c1")[0] == "VARIABLE_MISMATCH"
    assert _audit(led, "patient_id is tied to readmission (r = 0.3)", "c1")[0] == "VARIABLE_MISMATCH"
    led = dict(led, aliases={"patient_id": ["patient identifier"]})          # an alias the ledger declares still binds
    assert _audit(led, "The patient identifier is tied to readmission (r = 0.3)", "c1")[0] == "VARIABLE_MISMATCH"


def test_per_term_stat():  # a stat recorded per model term is read at the one column the claim names
    led = {"columns": ["age", "n_meds"], "group_columns": ["y"], "computations": [{
        "id": "m1", "test": "logit", "variables": ["y", "age", "n_meds"],
        "result": {"coef": {"const": -3.9, "age": 0.029, "n_meds": 0.007}, "p": {"age": 1.9e-07, "n_meds": 0.82}}}]}
    assert _audit(led, "Age is associated with readmission (p < 0.001)", "m1")[0] == "CLEAN"
    assert _audit(led, "n_meds is associated with readmission (p < 0.001)", "m1")[0] == "STAT_MISMATCH"
    assert _audit(led, "Age and n_meds are associated with readmission (p < 0.001)", "m1")[0] == "STAT_UNVERIFIABLE"


def test_log_shape_inference():  # an unfamiliar log shape converts by value structure; identifier columns are found
    import log_to_ledger as lt
    log = [{"call": f"run_{i}", "fn": "pearsonr" if i % 2 else "ttest", "inputs": {"x": "age", "y": "los"},
            "output": {"r": 0.1 * i, "p": 0.01}, "status": "ok", "message": None} for i in (1, 2, 3)]
    log.append({"call": "run_4", "fn": "ttest", "inputs": {"x": "age", "y": "los"}, "output": None, "status": "error",
                "message": "ValueError: nan"})
    ids = lt.id_columns(["pid", "age", "los", "sex"], [["P1", "7", "3", "F"], ["P2", "9", "4", "M"], ["P3", "7", "4", "F"]])
    led, _ = lt.convert(log, ["pid", "age", "los", "sex"], [], {}, ids)
    c = led["computations"]
    assert led["id_columns"] == ["pid"] and [x["id"] for x in c] == ["run_1", "run_2", "run_3", "run_4"]
    assert c[0]["test"] == "pearsonr" and c[0]["variables"] == ["age", "los"] and c[0]["result"]["r"] == 0.1
    assert c[3]["result"] is None and c[3]["error"] == "ValueError: nan", c[3]
    assert led["log_fields"] == {"id": "call", "test": "fn", "args": "inputs", "result": "output", "error": "message"}


def test_log_roles_do_not_depend_on_key_order():  # a timestamp, a duration and a status are not the id or the test
    import log_to_ledger as lt
    rows = [{"ts": f"2026-12-01T10:00:0{i}Z", "ms": 10 + i * i, "status": "error" if i == 3 else "ok",
             "fn": ["pearsonr", "ttest", "logit"][i - 1], "call": f"run_{i}", "inputs": {"x": "age", "y": "los"},
             "output": None if i == 3 else {"r": 0.1 * i, "p": 0.01}, "message": "ValueError: nan" if i == 3 else None}
            for i in (1, 2, 3)]                                       # short log: every fn differs, one call failed
    want = {"id": "call", "test": "fn", "args": "inputs", "result": "output", "error": "message"}
    for order in (list(rows[0]), list(rows[0])[::-1], ["fn", "status", "ms", "ts", "message", "output", "inputs", "call"]):
        led, _ = lt.convert([{k: r[k] for k in order} for r in rows], ["age", "los"], [], {})
        assert led["log_fields"] == want, (order, led["log_fields"])


def test_log_old_shape():  # the old key names convert as before, whatever else the rows carry
    import log_to_ledger as lt
    log = [{"timestamp": f"2026-12-01 10:00:0{i}", "tool": t, "id": f"c{i}", "args": {"column": "age", "by": "sex"},
            "note": "run with alpha=0.05", "meta": {"ms": 3 * i, "tokens": 100},
            "result": {"t": 2.5, "p": 0.01}, "error": None} for i, t in enumerate(["ttest", "anova", "chi_square"], 1)]
    log[1].update(result={}, error="ValueError: empty group")           # an empty result keeps its error message
    led, _ = lt.convert(log, ["age", "sex"], ["sex"], {})
    c = led["computations"]
    assert [(x["id"], x["test"]) for x in c] == [("c1", "ttest"), ("c2", "anova"), ("c3", "chi_square")], c
    assert c[0]["result"] == {"t": 2.5, "p": 0.01} and c[0]["error"] is None and c[0]["variables"] == ["age", "sex"]
    assert c[1]["error"] == "ValueError: empty group", c[1]
    log[2]["id"] = "c1"                                                  # a repeated id is still reported as one
    with tempfile.TemporaryDirectory() as d:
        lp, dp = os.path.join(d, "log.json"), os.path.join(d, "data.csv")
        json.dump(log, open(lp, "w"))
        open(dp, "w").write("age,sex\n1,F\n2,M\n")
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "log_to_ledger.py"), lp, dp, "--groups", "sex",
                            "-o", os.path.join(d, "ledger.json")], capture_output=True)
        assert r.returncode == 1 and b"repeats computation ids ['c1']" in r.stderr, r


def test_log_expression_arguments():  # a column inside an expression ("hba1c > 8") is a column the call used
    import log_to_ledger as lt
    log = [{"call": f"run_{i}", "fn": "proportion_by_group", "inputs": {"group": "hba1c > 8", "target": "y", "rows": "hba1c not missing"},
            "output": {"False": {"n": 20, "rate": 0.1}, "True": {"n": 9, "rate": 0.3}}} for i in (1, 2)]
    led, unknown = lt.convert(log, ["hba1c", "age", "y"], ["y"], {})
    assert led["computations"][0]["variables"] == ["hba1c", "y"] and unknown == [], (led["computations"][0], unknown)



def test_alias_problems():  # a phrase on two columns, a phrase that is a column name, a key that is no column
    led = {"columns": ["age", "los_days"], "group_columns": ["y"], "computations": [],
           "aliases": {"age": ["years", "stay"], "los_days": ["stay", "Age"], "nope": ["x"]}}
    probs = ba.alias_problems(led)
    assert any("both 'age' and 'los_days'" in x for x in probs), probs
    assert any("name of column 'age'" in x for x in probs), probs
    assert any("'nope' is not a column" in x for x in probs), probs
    assert ba.alias_problems({"columns": ["age"], "aliases": {"age": ["years"]}}) == []
    assert ba.alias_problems({"columns": ["Torque_Nm"], "derived": {"gap": []}, "aliases": {"Torque_Nm": ["torque"], "gap": ["the gap"]}}) == []
    for bad in ({"age": [""]}, {"age": None}, {"age": ["los days"]}, {"type": ["type"]}):
        assert ba.alias_problems({"columns": ["age", "los_days", "type"], "aliases": bad}), bad
    try:
        BindingGuard(["age", "los_days"], ["y"], aliases={"age": ["los days"]})
        raise AssertionError("guard accepted a conflicting alias")
    except ValueError:
        pass
    for order in (1, -1):  # the longer phrase wins whatever the key order
        al = dict(list({"temp": ["temperature"], "proc_temp": ["process temperature"]}.items())[::order])
        assert "proc_temp" in ba.resolve_columns("Process temperature rose", ["temp", "proc_temp"], {"aliases": al}, []), order
    rep = ba.run(dict(led, computations=[{"id": "c1", "test": "t", "variables": ["age"], "result": {"p": 0.01}}]),
                 [{"id": "k1", "text": "Older patients return (p = 0.01)", "cites": "c1"}])
    md = ba.to_markdown(rep)
    assert "Alias problems" in md and "| age | years; stay |" in md, md



def test_level_aliases():  # everyday words for a category value feed the direction check; no false alarm when right
    led = {"columns": ["dest"], "group_columns": ["y"],
           "level_aliases": {"dest": {"snf": ["skilled nursing facility"], "home": ["sent home"]}},
           "computations": [{"id": "c1", "test": "proportion_by_group", "variables": ["dest", "y"],
                             "result": {"home": {"n": 200, "rate": 0.11}, "rehab": {"n": 30, "rate": 0.11},
                                        "snf": {"n": 60, "rate": 0.20}}}]}
    assert _audit(led, "Patients at a skilled nursing facility were readmitted less often than those sent home", "c1")[0] == "SIGN_MISMATCH"
    assert _audit(led, "Patients at a skilled nursing facility were readmitted more often than those sent home", "c1")[0] == "CLEAN"
    assert ba.alias_problems(dict(led, level_aliases={"dest": {"snf": ["x"], "home": ["x"]}}))
    assert ba.alias_problems({"columns": ["hba1c"], "aliases": {"hba1c": ["HbA1c"]}}) == []   # own name in other case: harmless
    claims = [{"id": "k1", "text": "SNF rate 19.9% vs 11.4%", "cites": "c1"}]
    assert ba.uncovered_numbers("SNF 19.9% vs 11.4%.\nWard E has 25 patients.", claims) == [(2, "25")]



def test_level_alias_negation_and_inputs():  # a negated value phrase is not rewritten; bad files give messages
    led = {"columns": ["fu"], "group_columns": ["readmit"], "aliases": {"readmit": ["readmitted"]},
           "level_aliases": {"fu": {"1": ["received a follow-up"]}},
           "computations": [{"id": "c1", "test": "proportion_by_group", "variables": ["fu", "readmit"],
                             "result": {"0": {"n": 100, "rate": 0.16}, "1": {"n": 100, "rate": 0.10}}}]}
    assert _audit(led, "Patients who never received a follow-up were more likely to be readmitted", "c1")[0] == "CLEAN"
    assert _audit(led, "Patients who received a follow-up were more likely to be readmitted", "c1")[0] == "SIGN_MISMATCH"
    assert ba.input_problems([], []) and ba.input_problems({"aliases": []}, [{}]) and ba.input_problems({}, ["k"])
    assert ba.input_problems(led, [{"id": "k", "text": "x"}]) == []



def test_ledger_keeps_aliases():  # a rerun of the analysis keeps the alias maps written into the ledger by hand
    try:
        import pandas as pd
        from ledger import Ledger
    except ImportError:
        print("skip test_ledger_keeps_aliases: pandas not installed")
        return
    p = os.path.join(tempfile.mkdtemp(), "l.json")
    L = Ledger(pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]}), ["y"])
    L.save(p)
    with open(p) as f:
        j = json.load(f)
    j.update(aliases={"a": ["alpha"]}, level_aliases={"y": {"1": ["yes"]}})
    with open(p, "w") as f:
        json.dump(j, f)
    L.save(p)
    with open(p) as f:
        j = json.load(f)
    assert j["aliases"] == {"a": ["alpha"]} and j["level_aliases"] == {"y": {"1": ["yes"]}}



def test_level_and_case_edge_cases():  # "HDF: n = 115" is not a level; Unicode case folding; columns saved as numbers
    led = {"columns": ["Torque_Nm"], "group_columns": ["HDF"], "computations": [
        {"id": "c1", "test": "welch_ttest", "variables": ["Torque_Nm", "HDF"], "args": {"column": "Torque_Nm", "group_column": "HDF"},
         "result": {"t": 8.1, "p": 1e-9, "mean_a": 50.6, "mean_b": 39.5, "group_a": "1", "group_b": "0"}}]}
    assert _audit(led, "Torque_Nm is higher in HDF: n = 115 (t = 8.1)", "c1")[0] == "CLEAN"
    assert ba.apply_level_aliases("dose 50 \u03bcg", {"level_aliases": {"d": {"hi": ["50 \u00b5g"]}}})   # no KeyError
    assert ba.input_problems({"columns": [0, 1]}, [{"text": "x"}])
    led2 = {"columns": ["age"], "group_columns": ["y"], "computations": [{"id": "c1", "test": "welch_ttest",
            "variables": ["age", "y"], "result": {"t": 8.3, "p": 1e-9, "mean1": 70.7, "mean0": 64.3}}]}
    assert _audit(led2, "age is lower in y = 1 than in y = 0 (t = 8.3)", "c1")[0] == "SIGN_MISMATCH"
    assert ba.uncovered_numbers("1. Review the 2 wards", []) == [(1, "2")]
    led3 = {"columns": ["age", "n_meds"], "group_columns": ["y"], "computations": [{"id": "c1", "test": "logit",
            "variables": ["age", "n_meds", "y"], "result": {"p_n_meds": 0.782, "p_age": 1e-9, "pseudo_r2": 0.08}}]}
    assert _audit(led3, "n_meds shows no association after adjustment (p = 0.78)", "c1")[0] == "CLEAN"
    assert _audit(led3, "n_meds is associated after adjustment (p = 0.01)", "c1")[0] == "STAT_MISMATCH"



def test_not_columns_and_alias_changes():  # a phrase marked as no column stops a false match; alias edits are reported
    led = {"columns": ["discharge_to", "age"], "group_columns": ["y"],
           "computations": [{"id": "c1", "test": "welch_ttest", "variables": ["age", "y"], "result": {"t": 8.0, "p": 1e-9}}]}
    text = "Across 3,000 discharges, age is associated with y (t = 8.0)"
    assert _audit(led, text, "c1")[0] == "VARIABLE_MISMATCH"
    assert _audit(dict(led, not_columns=["discharges"]), text, "c1")[0] == "CLEAN"
    assert ba.alias_problems(dict(led, not_columns=["age"])) and ba.alias_problems(dict(led, not_columns=["x"], aliases={"age": ["x"]}))
    d = tempfile.mkdtemp()
    lp, cp, jp = (os.path.join(d, n) for n in ("l.json", "c.json", "a.json"))
    for path, obj in ((lp, led), (cp, [{"id": "k1", "text": text, "cites": "c1"}])):
        with open(path, "w") as f:
            json.dump(obj, f)
    assert ba.main([lp, cp, "--json", jp, "--out", os.devnull]) == 0
    with open(lp, "w") as f:
        json.dump(dict(led, not_columns=["discharges"], aliases={"age": ["years"]}), f)
    assert ba.main([lp, cp, "--json", jp, "--out", os.path.join(d, "a.md")]) == 0
    with open(os.path.join(d, "a.md")) as f:
        md = f.read()
    assert "changed since the first run" in md and 'added not_columns "discharges"' in md and "added aliases" in md, md
    assert ba.main([lp, cp, "--json", jp, "--out", os.path.join(d, "a.md")]) == 0          # a third, unchanged run
    with open(os.path.join(d, "a.md")) as f:
        assert 'added not_columns "discharges"' in f.read()                                    # still listed
    r = ba.audit_claim({"text": "bmi, like age, differs by y (t = 8.0)", "cites": "c1"},
                       dict(led, columns=["age", "bmi"], not_columns=["bmi, like"]), ba.index_computations(led)[0], strict=True)
    assert any(f.startswith("NOT_COLUMNS_APPLIED") for f in r["flags"]), r



def test_model_terms():  # a model's stats are read per term, nested or flat; never the first term's p for another
    V = ["age", "n_meds", "sex", "discharge_to", "readmit_30d"]
    flat = {"id": "c1", "test": "logit", "variables": V, "result": {"n": 2700, "pseudo_r2": 0.08,
            "or_age": 1.03, "p_age": 1.9e-06, "or_n_meds": 0.99, "p_n_meds": 0.782, "or_sex_M": 0.79, "p_sex_M": 0.046,
            "or_discharge_to_rehab": 1.01, "p_discharge_to_rehab": 0.97, "or_discharge_to_snf": 2.03, "p_discharge_to_snf": 1e-7}}
    nested = {"id": "c1", "test": "logit", "variables": V, "result": {"n": 2700,
              "C(discharge_to, Treatment('home'))[T.rehab]": {"or": 1.0, "p": 0.992},
              "C(discharge_to, Treatment('home'))[T.snf]": {"or": 2.02, "p": 1.4e-07},
              "C(sex)[T.M]": {"or": 0.79, "p": 0.0462}, "age": {"or": 1.03, "p": 1.8e-06}, "n_meds": {"or": 0.99, "p": 0.777}}}
    for comp in (flat, nested):
        led = {"columns": ["age", "n_meds", "sex", "discharge_to"], "group_columns": ["readmit_30d"],
               "aliases": {"readmit_30d": ["readmission"]}, "computations": [comp]}
        for text, want in (("After adjustment n_meds shows no association with readmission (p = 0.78)", "CLEAN"),
                           ("After adjustment age is associated with readmission (p < 0.001)", "CLEAN"),
                           ("After adjustment age is not associated with readmission (p = 0.78)", "STAT_MISMATCH"),
                           ("sex M had lower odds of readmission (p = 0.046)", "CLEAN"),
                           ("discharge_to snf vs home is associated with readmission (p < 0.001)", "CLEAN"),
                           ("discharge_to rehab vs home is associated with readmission (p < 0.001)", "STAT_MISMATCH")):
            got = _audit(led, text, "c1")[0]
            assert got == want, (comp["result"].get("p_age"), text, got)
        for text, want in (("discharge_to snf vs home: adjusted OR 2.0 (p < 0.001)", "CLEAN"),
                           ("discharge_to snf vs home: odds ratio of 3.03 (p < 0.001)", "STAT_MISMATCH_EXT"),
                           ("age or n_meds: age OR 1.03 per year (p < 0.001)", "CLEAN")):
            got = _audit(led, text, "c1")[0]
            assert got == want, (text, got)
        comps, _ = ba.index_computations(led)
        r = ba.audit_claim({"text": "snf: OR 2.03", "cites": "c1", "stated": {"or": 2.03}}, led, comps, strict=True)
        assert r["verdict"] != "STAT_MISMATCH_EXT"                     # a stated field, no crash
        v, flags = _audit(led, "age and n_meds each have an adjusted OR of 5.00", "c1")
        assert any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (v, flags)
        v, flags = _audit(led, "discharge_to is associated with readmission (p < 0.001)", "c1")
        assert v == "CLEAN" and any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (v, flags)
        for text in ("After adjustment for n_meds, age is associated with readmission (p < 0.001)",   # two model columns:
                     "Unlike n_meds, age is associated with readmission (p < 0.001)"):                # whose p is not said
            v, flags = _audit(led, text, "c1")
            assert v == "CLEAN" and any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (text, v, flags)
    wrapped = dict(nested, result={"n": 2700, "p": 1e-9, "terms": dict(nested["result"], Intercept={"or": 0.02, "p": 1e-30})})
    led = {"columns": V[:4], "group_columns": ["readmit_30d"], "computations": [wrapped]}       # the table one level down
    assert _audit(led, "n_meds shows no association with readmit_30d (p = 0.78)", "c1")[0] == "CLEAN"
    assert _audit(led, "n_meds is associated with readmit_30d (p < 0.001)", "c1")[0] == "STAT_MISMATCH"
    one = {"id": "c1", "test": "ols", "variables": ["age", "los_days"],                        # an intercept is a term too
           "result": {"Intercept": {"coef": -3.9, "p": 1e-30}, "age": {"coef": 0.03, "p": 0.2}}}
    led = {"columns": ["age"], "group_columns": ["los_days"], "computations": [one]}
    assert _audit(led, "age is not associated with los_days (p = 0.2)", "c1")[0] == "CLEAN"
    assert _audit(led, "age is associated with los_days (p < 0.001)", "c1")[0] == "STAT_MISMATCH"


def test_model_terms_interaction_and_prefix():  # an interaction belongs to all its columns, whatever the hash seed
    res = {"age": {"or": 1.03, "p": 0.0004}, "sex": {"or": 0.8, "p": 0.5}, "age:sex": {"or": 1.0, "p": 0.9}}
    terms, used = ba._model_terms(res, ["sex", "age", "y"])
    assert {k: v[0] for k, v in terms.items()} == {"age": ("age",), "sex": ("sex",), "age:sex": ("age", "sex")} and used == set(res)
    assert ba._model_terms({"p_bmi": 0.01, "p_age": 0.3, "p_bmi_age": 0.8}, ["age", "bmi"])[0]["bmi_age"][0] == ("age", "bmi")
    led = {"columns": ["age", "sex"], "group_columns": ["y"],
           "computations": [{"id": "c1", "test": "logit", "variables": ["age", "sex", "y"], "result": res}]}
    assert _audit(led, "age is associated with y (p < 0.001)", "c1")[0] == "CLEAN"
    assert _audit(led, "age is not associated with y (p = 0.5)", "c1")[0] == "STAT_MISMATCH"
    assert _audit(led, "sex is not associated with y (p = 0.5)", "c1")[0] == "CLEAN"
    v, flags = _audit(led, "the age by sex interaction is not significant (p = 0.9)", "c1")
    assert v == "CLEAN" and any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (v, flags)
    res = {"p_age": 0.0004, "p_age_group_65plus": 0.6, "p_age_group_under40": 0.2}             # a column inside a longer one
    led = {"columns": ["age", "age_group"], "group_columns": ["y"],
           "computations": [{"id": "c1", "test": "logit", "variables": ["age", "age_group", "y"], "result": res}]}
    assert _audit(led, "age is associated with y (p < 0.001)", "c1")[0] == "CLEAN"
    assert _audit(led, "age_group 65plus is not associated with y (p = 0.6)", "c1")[0] == "CLEAN"
    assert _audit(led, "age_group 65plus is associated with y (p < 0.001)", "c1")[0] == "STAT_MISMATCH"


def test_not_a_model():  # a key that only contains a column name is no model term: the record keeps its own p
    def led(variables, result, cols, groups):
        return {"columns": cols, "group_columns": groups,
                "computations": [{"id": "c1", "test": "x", "variables": variables, "result": result}]}
    cases = [  # (ledger, a true claim, the same claim with a wrong p)
        (led(["los_days", "discharge_to"], {"t": 2.17, "p": 0.03, "mean_los_days_home": 4.2, "mean_los_days_snf": 5.1,
                                             "n_los_days_home": 900, "n_los_days_snf": 300}, ["los_days", "discharge_to"], []),
         "los_days was longer for snf (p = 0.03)", "los_days was longer for snf (p < 0.001)"),
        (led(["age", "discharge_to"], {"t": 2.17, "p": 0.03, "mean_age": {"home": 61.0, "snf": 70.2},
                                        "sd_age": {"home": 12.0, "snf": 11.0}}, ["age", "discharge_to"], []),
         "mean age differs by discharge_to (p = 0.03)", "age differs by discharge_to (p < 0.001)"),
        (led(["sex", "readmit_30d"], {"chi2": 5.2, "p": 0.02, "sex": {"M": 1200, "F": 1500},
                                       "readmit_30d": {"0": 2300, "1": 400}}, ["sex"], ["readmit_30d"]),
         "sex is associated with readmit_30d (chi2 = 5.2, p = 0.02)", "sex is associated with readmit_30d (p = 0.5)"),
        (led(["diabetes", "readmit_30d"], {"chi2": 6.1, "p": 0.013, "diabetes": {"n": 800, "rate": 0.17},
                                            "no_diabetes": {"n": 2200, "rate": 0.12}}, ["diabetes"], ["readmit_30d"]),
         "There is no doubt that diabetes goes with readmit_30d (p = 0.013)", "diabetes goes with readmit_30d (p < 0.001)"),
        (led(["a", "b"], {"t": 3.1, "p": 0.002, "d": 0.4, "mean_a": 5.0, "mean_b": 4.0, "n_a": 50, "n_b": 60,
                           "group_a": "1", "group_b": "0"}, ["a"], ["b"]),                      # ledger.py's own t-test record
         "a differs by b (t = 3.1, p = 0.002)", "a differs by b (p = 0.2)"),
        (led(["hba1c", "ward", "readmit_30d"], {"n_hba1c_missing": 300, "n_ward_E": 25, "n_rehab": 311, "p": 0.04},
             ["hba1c", "ward"], ["readmit_30d"]),
         "hba1c missingness differs by ward (p = 0.04)", "hba1c missingness differs by ward (p = 0.4)"),
        (led(["age", "sex", "readmit_30d"], {"p": {"age": 1e-6, "sex_M": 0.04}, "or_age": 1.03, "or_sex_M": 0.79},
             ["age", "sex"], ["readmit_30d"]),
         "age is associated with readmit_30d (p < 0.001)", "age is associated with readmit_30d (p = 0.5)"),
    ]
    for ledger, true, wrong in cases:
        comp = ledger["computations"][0]
        assert ba._model_terms(comp["result"], comp["variables"]) == ({}, set()), comp["result"]
        v, flags = _audit(ledger, true, "c1")
        assert v == "CLEAN" and not any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (true, v, flags)
        assert _audit(ledger, wrong, "c1")[0] == "STAT_MISMATCH", wrong
    matrix = {"age": {"bmi": 0.30, "los": 0.10}, "bmi": {"age": 0.30, "los": 0.05}, "los": {"age": 0.10, "bmi": 0.05}}
    assert ba._model_terms(matrix, ["age", "bmi", "los"]) == ({}, set())


def test_odds_ratio_reading():  # never the word "or"; the number's own digits set the tolerance; no input raises
    read = lambda text, **stated: ba.parse_stated({"text": text, "stated": stated}).get("or")
    for text in ("age or sex 2 groups", "SNF OR rehab 3 levels", "Or 2 groups", "aged 65 OR 70 years", "n_meds 2 OR 3 at a time",
                 "OR 95% CI 0.92 to 1.06", "ORs 1.2 and 1.4", "FOR 2 weeks"):
        assert read(text) is None, text
    for text, want in (("odds ratio of 0.55 (95% CI 0.44 to 0.70)", 0.55), ("adjusted OR 1.96 (1.53 to 2.52)", 1.96),
                       ("Odds Ratio = 2.03", 2.03), ("OR = 1e-3", 0.001), ("p = 0.78 or 0.99; OR 0.98", 0.98)):
        assert read(text) == want, text
    assert read("OR 9.99", **{"or": "2.03"}) == 2.03 and read("OR 9.99", **{"or": None}) == 9.99
    assert read("OR 9.99", **{"or": "n/a"}) == 9.99 and read("OR 9.99", **{"or": float("nan")}) == 9.99
    tol = lambda text, **stated: ba.parse_stated({"text": text, "stated": stated})["or_tol"]
    for got, want in ((tol("OR 2.03"), 0.005), (tol("OR 2"), 0.5), (tol("OR = 1e-3"), 0.0005), (tol("OR 2.03 × 10^-2"), 0.00005),
                      (tol("", **{"or": 2}), 0.5), (tol("", **{"or": "2.030"}), 0.0005), (tol("", **{"or": 1e-05}), 5e-6),
                      (tol("", **{"or": 2.03, "or_tol": 100}), 0.005)):          # the claims file does not set the tolerance
        assert abs(got - want) <= 2e-9, (got, want)
    assert "or_tol" not in ba.parse_stated({"text": "no odds ratio", "stated": {"or_tol": 5}})
    for bad in ("OR 2 × 10^400", "OR 1×10^9999999", "p = 2 × 10^400", "r = 1 x 10^5000", "OR 1e999", "OR " + "9" * 400):
        ba.parse_stated({"text": bad})                                           # no OverflowError, no minutes-long power
    assert ba._to_float("1×10^9999999") == float("inf") and ba._to_float("1.2 × 10^-3") == 0.0012
    V = ["age", "n_meds", "followup_7d", "ward", "readmit_30d"]
    res = {"age": {"or": 1.0294, "p": 1.9e-06}, "n_meds": {"or": 0.9901, "p": 0.782}, "followup_7d": {"or": 0.5541, "p": 9e-7},
           "C(ward)[T.B]": {"or": 1.09, "p": 0.59}}
    led = lambda r: {"columns": V[:4], "group_columns": V[4:], "computations": [{"id": "c1", "test": "logit", "variables": V, "result": r}]}
    for text, want in (("followup_7d: OR 0.6", "CLEAN"), ("followup_7d: OR 0.55", "CLEAN"), ("followup_7d: OR 0.554", "CLEAN"),
                       ("followup_7d: OR 0.56", "STAT_MISMATCH_EXT"), ("followup_7d: OR = 1e-1", "STAT_MISMATCH_EXT"),
                       ("followup_7d: OR 5.541 × 10^-1", "CLEAN"), ("age 65 OR 70 years: p < 0.001", "CLEAN"),
                       ("n_meds: OR 95% CI 0.92 to 1.06", "CLEAN")):
        assert _audit(led(res), text, "c1")[0] == want, text
    comps, _ = ba.index_computations(led(res))
    r = ba.audit_claim({"text": "n_meds", "cites": "c1", "stated": {"or": 9, "or_tol": 100}}, led(res), comps, strict=True)
    assert r["verdict"] == "STAT_MISMATCH_EXT", r
    # an odds ratio outside the term table (a term whose p is null, an intercept without p, a model-wide key) is no term's
    for stray in ({"C(ward)[T.E]": {"or": 12.3, "p": None}}, {"Intercept": {"or": 0.02}}, {"or": 7.7}):
        for text in ("age and n_meds: adjusted OR 1.03 for age", "adjusted OR 0.55 with follow-up"):
            v, flags = _audit(led(dict(res, **stray)), text, "c1")
            assert v == "CLEAN" and any(f.startswith("STAT_TERM_UNCLEAR") for f in flags), (stray, text, v, flags)
        assert _audit(led(dict(res, **stray)), "n_meds: OR 0.99", "c1")[0] == "CLEAN"
        assert _audit(led(dict(res, **stray)), "n_meds: OR 1.99", "c1")[0] == "STAT_MISMATCH_EXT"


def test_odds_ratio_forms_and_flags():  # more written forms are read; what is not read or not recorded is flagged
    read = lambda text, **stated: ba.parse_stated({"text": text, "stated": stated})
    for text, want in (("aOR 2.03", 2.03), ("odds ratio (OR) of 2.03", 2.03), ("the odds ratio was 2.03", 2.03), ("OR was 2", 2.0),
                       ("OR, 2.03", 2.03), ("the odds ratio of n_meds is 0.998 (95% CI 0.933 to 1.07)", 0.998),
                       ("the odds ratio for male sex is 0.824", 0.824), ("Adjusted OR for male sex is 0.79 (0.62 to 1.00)", 0.79)):
        st = read(text)
        assert st.get("or") == want and "or_unread" not in st, (text, st)
    for text in ("ORs 1.2 and 1.4", "odds ratios of 1.2 and 1.4", "Fisher odds ratio for snf vs the rest 1.94", "OR for female sex 0.79",
                 "the snf odds ratio stays at 2.03", "odds ratio for hba1c above 8.5 was 1.3", "odds ratio with p = 0.78",
                 "odds ratio for patients with 2 prior admissions was 1.9", "odds ratio 95% CI 0.92 to 1.06"):
        st = read(text)
        assert st.get("or") is None and st.get("or_unread"), (text, st)
    for text in ("age or sex 2 groups", "SNF OR rehab 3 levels", "aged 65 OR 70 years", "Or 2 groups", "the odds ratio was near one (p = 0.78)",
                 "Adjusted odds ratios are given below. The model was fitted on 2,700 patients", "1.34 times the odds",
                 "OR 95% CI 0.92 to 1.06"):
        st = read(text)
        assert st.get("or") is None and "or_unread" not in st, (text, st)
    for stated in ({"odds_ratio": 2.03}, {"OR": "2.03"}, {"Odds Ratio": 2.03}):               # the field under another name
        st = read("OR 9.99", **stated)
        assert st["or"] == 2.03 and abs(st["or_tol"] - 0.005) < 2e-9 and "or_unread" not in st, (stated, st)
    assert read("OR 9.99", **{"OR": "n/a", "odds_ratio": 2.0})["or_tol"] < 0.06                # the digits of the value that was read
    assert read("OR 9.99", **{"or": 1.5, "odds_ratio": 2.03})["or"] == 1.5
    V = ["age", "n_meds", "followup_7d", "readmit_30d"]
    res = {"age": {"or": 1.0294, "p": 1.9e-06}, "n_meds": {"or": 0.9901, "p": 0.782}, "followup_7d": {"or": 0.5541, "p": 9e-7}}
    led = lambda r: {"columns": V[:3], "group_columns": V[3:], "computations": [{"id": "c1", "test": "logit", "variables": V, "result": r}]}
    for text, want in (("the odds ratio of n_meds is 0.99 (p = 0.78)", "CLEAN"), ("the odds ratio of n_meds is 1.99 (p = 0.78)", "STAT_MISMATCH_EXT"),
                       ("n_meds: aOR 1.99", "STAT_MISMATCH_EXT"), ("n_meds: odds ratio (OR) of 0.99", "CLEAN")):
        assert _audit(led(res), text, "c1")[0] == want, text
    v, flags = _audit(led(res), "n_meds: Fisher odds ratio for n_meds vs the rest 1.99", "c1")
    assert v == "CLEAN" and any(f.startswith("ODDS_RATIO_NOT_READ") for f in flags), (v, flags)
    comps, _ = ba.index_computations(led(res))
    r = ba.audit_claim({"text": "followup_7d: OR 1.80 without follow-up", "cites": "c1"}, led(res), comps, strict=True)
    assert r["verdict"] == "STAT_MISMATCH_EXT" and "1 / the recorded" in r["reason"], r           # the other level: said so
    r = ba.audit_claim({"text": "followup_7d: OR 0.65", "cites": "c1"}, led(res), comps, strict=True)
    assert r["verdict"] == "STAT_MISMATCH_EXT" and "1 / the recorded" not in r["reason"], r
    for result in ({"exp(coef)": 0.5541, "p": 9e-7}, {"or": "0.55 (0.44-0.70)", "p": 9e-7}, {"or": [0.5541, 0.44, 0.70], "p": 9e-7},
                   "OR = 0.5541, p = 9e-7"):                                                  # an odds ratio the script cannot read
        one = {"columns": ["followup_7d"], "group_columns": ["readmit_30d"],
               "computations": [{"id": "c1", "test": "fisher_exact", "variables": ["followup_7d", "readmit_30d"], "result": result}]}
        v, flags = _audit(one, "followup_7d: OR 0.95 (p < 0.001)", "c1")
        assert v == "CLEAN" and any(f.startswith("QUANTITY_NOT_RECORDED: the claim states an odds ratio") for f in flags), (result, v, flags)
    v, flags = _audit(led(res), "followup_7d: OR 0.55", "c1")
    assert v == "CLEAN" and not flags, flags



def test_gaps_closed():  # value aliases name a model term; 2x2 tables give a direction; rates and counts are compared
    led = {"columns": ["age", "discharge_to", "followup_7d"], "group_columns": ["readmit_30d", "followup_7d", "discharge_to"],
           "aliases": {"readmit_30d": ["readmitted"]},
           "level_aliases": {"discharge_to": {"snf": ["skilled nursing facility"]},
                             "followup_7d": {"1": ["with a 7-day follow-up"]}},
           "computations": [
               {"id": "m", "test": "logit", "variables": ["age", "discharge_to", "readmit_30d"], "result": {"terms": {
                   "C(discharge_to)[T.rehab]": {"or": 1.0, "p": 0.97}, "C(discharge_to)[T.snf]": {"or": 2.03, "p": 1e-7},
                   "age": {"or": 1.03, "p": 2e-6}}}},
               {"id": "f", "test": "fisher_exact", "variables": ["readmit_30d", "followup_7d"],
                "args": {"col_a": "readmit_30d", "col_b": "followup_7d"},
                "result": {"odds_ratio": 0.58, "p": 5e-7, "table": {"0": {"0": 1236, "1": 1372}, "1": {"0": 239, "1": 153}}}},
               {"id": "r", "test": "rate", "variables": ["readmit_30d"], "result": {"proportion": 0.1307, "n": 3000, "events": 392}}]}
    assert _audit(led, "Discharge to a skilled nursing facility: adjusted OR 2.03", "m")[0] == "CLEAN"
    assert _audit(led, "Discharge to a skilled nursing facility: adjusted OR 3.03", "m")[0] == "STAT_MISMATCH_EXT"
    assert _audit(led, "Patients with a 7-day follow-up were readmitted less often (p < 0.001)", "f")[0] == "CLEAN"
    assert _audit(led, "Patients with a 7-day follow-up were readmitted more often (p < 0.001)", "f")[0] == "SIGN_MISMATCH"
    v, flags = _audit(led, "392 of 3,000 patients were readmitted (13.1%)", "r")
    assert v == "CLEAN" and not any("NOT_RECORDED" in f for f in flags), flags
    v, flags = _audit(led, "392 of 3,000 patients were readmitted (15.1%)", "r")
    assert any(f.startswith("RATE_NOT_RECORDED") for f in flags), flags
    v, flags = _audit(led, "492 of 3,000 patients were readmitted", "r")
    assert any(f.startswith("COUNT_NOT_RECORDED") for f in flags), flags
    v, flags = _audit(led, "10.0% of patients with followup_7d = 1 were readmitted", "f")    # 153/1525 from the table
    assert not any(f.startswith("RATE_NOT_RECORDED") for f in flags), flags
    v, flags = _audit(led, "OR 2.03 (95% CI 1.56 to 2.65) for discharge_to snf", "m")         # a CI level is no rate
    assert not any(f.startswith("RATE_NOT_RECORDED") for f in flags), flags


def test_value_alias_names_the_terms_level():  # a term recorded for another value than the alias names is not the claim's
    terms = {"C(sex)[T.M]": {"or": 0.79, "p": 0.046}, "followup_7d": {"or": 0.58, "p": 2e-6}, "age": {"or": 1.03, "p": 2e-6},
             "C(discharge_to)[T.snf]": {"or": 2.03, "p": 1e-7}}
    led = {"columns": ["age", "sex", "followup_7d", "discharge_to"], "group_columns": ["readmit_30d"],
           "level_aliases": {"sex": {"F": ["women"], "M": ["men"]}, "discharge_to": {"home": ["discharged home"]},
                             "followup_7d": {"1": ["with a 7-day follow-up"], "0": ["no 7-day follow-up"]}},
           "computations": [{"id": "m", "test": "logit", "variables": ["age", "sex", "followup_7d", "discharge_to", "readmit_30d"],
                             "result": {"terms": terms}}]}
    for right, wrong in (("Men: adjusted OR 0.79", "Men: adjusted OR 0.89"),
                         ("Patients with a 7-day follow-up: adjusted OR 0.58", "Patients with a 7-day follow-up: adjusted OR 0.68"),
                         # the term's own level in the record's words, next to an alias of the reference level
                         ("snf rather than discharged home: adjusted OR 2.03", "snf rather than discharged home: adjusted OR 3.03")):
        v, flags = _audit(led, right, "m")
        assert v == "CLEAN" and not flagged(flags, "STAT_TERM_UNCLEAR"), (right, v, flags)
        assert _audit(led, wrong, "m")[0] == "STAT_MISMATCH_EXT", wrong
    # the record holds no odds ratio for women, for no follow-up or for home: wrong or right, the number is not checked
    for text in ("Women: adjusted OR 0.79", "Women: adjusted OR 1.27", "Patients with no 7-day follow-up: adjusted OR 0.58",
                 "Patients with no 7-day follow-up: adjusted OR 1.72", "Patients discharged home: adjusted OR 2.03"):
        v, flags = _audit(led, text, "m")
        assert v == "CLEAN" and flagged(flags, "STAT_TERM_UNCLEAR"), (text, v, flags)


def test_count_table_names_both_columns():  # the outcome alone is never the group; string args and bad tables do not raise
    tab = {"0": {"0": 1236, "1": 239}, "1": {"0": 1372, "1": 153}}          # table[followup_7d][readmit_30d]: 16.2 % against 10.0 %
    comp = {"id": "f", "test": "fisher_exact", "variables": ["followup_7d", "readmit_30d"],
            "args": {"col_a": "followup_7d", "col_b": "readmit_30d"}, "result": {"odds_ratio": 0.58, "p": 5e-7, "table": tab}}
    led = {"columns": ["age", "followup_7d"], "group_columns": ["readmit_30d"], "computations": [comp],
           "aliases": {"readmit_30d": ["readmitted", "readmission"]}}
    for text, want in (("followup_7d = 0 is associated with a higher readmit_30d rate", "CLEAN"),
                       ("followup_7d = 0 is associated with a lower readmit_30d rate", "SIGN_MISMATCH"),
                       ("followup_7d = 1 is associated with a lower readmit_30d rate", "CLEAN"),
                       ("followup_7d = 1 is associated with a higher readmit_30d rate", "SIGN_MISMATCH"),
                       ("Patients without followup_7d were readmitted more often", "CLEAN"),
                       ("Patients without followup_7d were readmitted less often", "SIGN_MISMATCH"),
                       ("Readmission was less likely with followup_7d = 1 than with followup_7d = 0", "CLEAN"),
                       ("Readmission was more likely with followup_7d = 1 than with followup_7d = 0", "SIGN_MISMATCH"),
                       ("Non-readmitted patients more often had followup_7d = 1", "CLEAN"),
                       ("Non-readmitted patients less often had followup_7d = 1", "SIGN_MISMATCH")):
        v, flags = _audit(led, text, "f")
        assert v == want and not flagged(flags, "DIRECTION_UNCHECKED"), (text, v, flags)
    # true claims whose group is written in words the script does not read: the outcome alone is not taken for the group
    for text in ("Patients who missed their visit were readmitted more often", "Readmission was more likely when the early visit did not happen",
                 "Patients lacking early outpatient contact had a higher readmission rate"):
        v, flags = _audit(led, text, "f")
        assert v == "CLEAN" and flagged(flags, "DIRECTION_UNCHECKED"), (text, v, flags)
    for args in (json.dumps(comp["args"]), ["followup_7d", "readmit_30d"], None):                 # arguments as a JSON string, a list, absent
        one = dict(led, computations=[dict(comp, args=args)])
        assert _audit(one, "followup_7d is associated with readmit_30d (p < 0.001)", "f")[0] == "CLEAN", args
    assert _audit(dict(led, computations=[dict(comp, args=json.dumps(comp["args"]))]),
                  "followup_7d = 0 is associated with a lower readmit_30d rate", "f")[0] == "SIGN_MISMATCH"
    for bad in ({"0": {"0": 5, "1": 3}, "1": {"0": 2, "2": 9}}, {"0": {"0": 5, "1": 3}, "1": {"0.0": 2, "1.0": 9}},
                {"0": {"0": None, "1": 3}, "1": {"0": 2, "1": 9}}, {"0": {"0": float("inf"), "1": 3}, "1": {"0": 2, "1": 9}},
                {"0": {"0": float("nan"), "1": 3}, "1": {"0": 2, "1": 9}}, {"0": {"0": 0, "1": 0}, "1": {"0": 2, "1": 9}}, [[5, 3], [2, 9]], "5 3 / 2 9"):
        one = dict(led, computations=[dict(comp, result={"p": 5e-7, "table": bad})])
        v, flags = _audit(one, "followup_7d = 0 is associated with a lower readmit_30d rate (10.0%, 2 of 11)", "f")
        assert v == "CLEAN", (bad, v, flags)
    # string levels: the group is read by its level names, the outcome's level by its column
    sex = dict(comp, variables=["sex", "readmit_30d"], args={"col_a": "sex", "col_b": "readmit_30d"},
               result={"p": 0.04, "table": {"F": {"0": 1298, "1": 217}, "M": {"0": 1310, "1": 175}}})
    led2 = dict(led, computations=[sex], level_aliases={"sex": {"F": ["women"], "M": ["men"]}})
    assert _audit(led2, "Women were readmitted more often than men", "f")[0] == "CLEAN"
    assert _audit(led2, "Men were readmitted more often than women", "f")[0] == "SIGN_MISMATCH"
    assert _audit(led2, "Women were more often non-readmitted than men", "f")[0] == "SIGN_MISMATCH"


def test_rate_and_count_inputs():  # infinite and missing numbers, numbers kept as text, a zero count, a record of many counts
    rec = lambda res: {"columns": ["age"], "group_columns": ["readmit_30d"], "computations": [  # noqa: E731
        {"id": "r", "test": "rate", "variables": ["readmit_30d"], "result": res}]}
    text = "392 of 3,000 patients were readmitted (13.1%)"
    for res in ({"odds_ratio": float("inf"), "p": 0.004, "n": 40}, {"x": float("-inf"), "p": 0.01}, {"x": float("nan"), "p": 0.01},
                {"p": 0.01, "table": {"0": {"0": float("nan"), "1": 3}, "1": {"0": 2, "1": 9}}}):
        v, flags = _audit(rec(res), text, "r")                   # no exception; the record gives neither number
        assert v == "CLEAN" and flagged(flags, "RATE_NOT_RECORDED") and flagged(flags, "COUNT_NOT_RECORDED"), (res, v, flags)
    for res in ("proportion = 0.1307, n = 3000, events = 392", {"proportion": "0.1307", "n": "3000", "events": "392"},
                {"summary": "392/3000 readmitted (13.07%)"}, {"n": 3000, "events": 392, "by_ward": {f"w{i}": i + 1 for i in range(300)}}):
        v, flags = _audit(rec(res), text, "r")
        assert v == "CLEAN" and not any("NOT_RECORDED" in f for f in flags), (res, flags)
    v, flags = _audit(rec({"proportion": 0.0, "n": 25, "events": 0}), "0 of 25 patients were readmitted (0%)", "r")
    assert not any("NOT_RECORDED" in f for f in flags), flags
    v, flags = _audit(rec({"proportion": 0.1307, "n": 3000, "events": 392}), "Readmitted: 492 of 3,000.", "r")   # at the end of a sentence
    assert flagged(flags, "COUNT_NOT_RECORDED"), flags
    v, flags = _audit(rec({"proportion": 0.1307, "n": 3000, "events": 392}), "Dose 5 of 12.5 mg; 31.1% readmitted", "r")
    assert flagged(flags, "RATE_NOT_RECORDED") and not flagged(flags, "COUNT_NOT_RECORDED"), flags



def test_nested_levels_and_q():  # a model nested by column then level; a stated q against the recorded q
    led = {"columns": ["age", "discharge_to", "sex"], "group_columns": ["readmit_30d"],
           "level_aliases": {"discharge_to": {"snf": ["skilled nursing facility"]}},
           "computations": [
               {"id": "m", "test": "logit", "variables": ["age", "discharge_to", "readmit_30d"], "result": {
                   "discharge_to": {"rehab": {"or": 1.0, "p": 0.97}, "snf": {"or": 2.03, "p": 1e-7}},
                   "age": {"or": 1.03, "p": 2e-6}}},
               {"id": "b", "test": "benjamini_hochberg", "variables": ["age", "sex"], "result": {
                   "q": {"age": 1e-14, "sex": 0.0557}}}]}
    assert _audit(led, "discharge_to snf vs home: adjusted OR 2.03 (p < 0.001)", "m")[0] == "CLEAN"
    assert _audit(led, "Skilled nursing facility: adjusted OR 3.03", "m")[0] == "STAT_MISMATCH_EXT"
    assert _audit(led, "age: adjusted OR 1.03 (p < 0.001)", "m")[0] == "CLEAN"
    assert _audit(led, "sex does not survive correction (q = 0.056)", "b")[0] == "CLEAN"
    assert _audit(led, "sex survives correction (q = 0.012)", "b")[0] == "STAT_MISMATCH_EXT"
    assert _audit(led, "age survives correction (q < 0.001)", "b")[0] == "CLEAN"
    v, flags = _audit(led, "two tests remain below q = 0.01", "b")              # several q values, no column named
    assert v == "CLEAN" and any(f.startswith("Q_NOT_MATCHED") for f in flags), (v, flags)
    led2 = {"columns": ["ward"], "group_columns": ["readmit_30d"], "computations": [{"id": "w", "test": "chi_square",
            "variables": ["ward", "readmit_30d"], "result": {"p": 0.03, "chi2": 11.2,
            "ward": {"A": {"n": 500, "rate": 0.1, "p": 0.5}, "icu": {"n": 90, "rate": 0.3, "p": 0.01}}}}]}
    assert _audit(led2, "readmission differs by ward (p = 0.03)", "w")[0] == "CLEAN"         # the record's own p


def test_q_level_tolerance_and_inputs():  # the level of the correction is no q value; exponents; values the script cannot read
    def led(res, args=None):
        return {"columns": ["age", "sex", "ward"], "group_columns": ["readmit_30d"], "computations": [
            {"id": "b", "test": "benjamini_hochberg", "variables": ["age", "sex", "ward", "readmit_30d"],
             "args": {"family": ["c1", "c2", "c3"]} if args is None else args, "result": res}]}
    by_id = {"alpha": 0.05, "m": 3, "q": {"c1": 1e-14, "c2": 0.0557, "c3": 0.61}, "survivors": ["c1"], "errored": []}   # ledger.py's record
    by_col = {"alpha": 0.05, "q": {"age": 1e-14, "sex": 0.0557, "ward": 0.61}}
    for res in (by_id, by_col, {"q": [1e-14, 0.0557, 0.61], "alpha": 0.05}):
        for text in ("One of the three unadjusted tests remains below q = 0.05 after Benjamini-Hochberg correction",
                     "age survives Benjamini-Hochberg correction at q = 0.05"):
            v, flags = _audit(led(res), text, "b")
            assert v == "CLEAN" and flagged(flags, "Q_LEVEL_NOT_COMPARED"), (res, text, v, flags)
        v, flags = _audit(led(res), "sex does not survive correction (q = 0.056)", "b")       # a q value: compared, no flag
        assert v == "CLEAN" and not flagged(flags, "Q_LEVEL_NOT_COMPARED"), (res, v, flags)
        v, flags = _audit(led(res), "sex survives correction (q = 0.012)", "b")
        if res is by_col:                                   # read at the named column: a failure
            assert v == "STAT_MISMATCH_EXT", (res, v)
        else:                                               # no column key to read it at: flagged, not failed
            assert v == "CLEAN" and flagged(flags, "Q_NOT_MATCHED"), (res, v, flags)
    v, flags = _audit(led(by_col), "ward does not survive correction at q < 0.05", "b")       # a bound at the level
    assert v == "CLEAN" and flagged(flags, "Q_LEVEL_NOT_COMPARED"), (v, flags)
    assert _audit(led(by_col), "ward survives correction (q < 0.001)", "b")[0] == "STAT_MISMATCH_EXT"
    v, flags = _audit(led({"q": [1e-14, 0.0557, 0.61]}, args={"alpha": 0.05}), "One test survives at q = 0.05", "b")   # the level in the arguments
    assert v == "CLEAN" and flagged(flags, "Q_LEVEL_NOT_COMPARED"), (v, flags)
    assert _audit(led({"q": {"age": 1e-14, "sex": 0.0557}, "p": 0.045}), "sex survives correction (q = 0.045)", "b")[0] == "STAT_MISMATCH_EXT"   # a p is no level
    v, flags = _audit(led({"q": [1e-14, 0.0557, 0.61]}), "One test survives at q = 0.05", "b")   # no level recorded
    assert v == "CLEAN" and flagged(flags, "Q_NOT_MATCHED"), (v, flags)                      # flagged, not failed
    # a number written with an exponent is compared to its own digits
    assert _audit(led({"q": {"sex": 0.0496}}), "sex survives correction (q = 1.2e-5)", "b")[0] == "STAT_MISMATCH_EXT"
    assert _audit(led({"q": {"sex": 0.0496}}), "sex survives correction (q = 5.0e-2)", "b")[0] == "CLEAN"
    assert _audit(led({"q": {"age": 3.57e-9}}), "age survives correction (q = 3.6e-9)", "b")[0] == "CLEAN"
    assert _audit(led({"q": {"age": 3.57e-9}}), "age survives correction (q = 3.6 × 10⁻⁹)", "b")[0] == "CLEAN"
    assert _audit(led({"q": {"age": 0.0496}}), "age survives correction (q = 3.6e-9)", "b")[0] == "STAT_MISMATCH_EXT"
    # numbers kept as text are read; an entry that cannot be read leaves the q unchecked, it never fails the claim
    assert _audit(led({"q": {"age": "1e-14", "sex": "0.0557"}}), "sex survives correction (q = 0.012)", "b")[0] == "STAT_MISMATCH_EXT"
    assert _audit(led({"q": "0.0557"}), "sex does not survive correction (q = 0.056)", "b")[0] == "CLEAN"
    for res in ({"q": {"age": "<0.001", "sex": 0.0557}}, {"q": {"values": {"age": 1e-14, "sex": 0.0557}, "n": 0.5}},
                {"q": [{"column": "age", "q": 1e-14}, 0.0557]}):
        assert _audit(led(res), "age and sex: q < 0.001 and q = 0.056", "b")[0] == "CLEAN", res
    assert flagged(_audit(led({"q": {"age": 1e-14, "sex": 0.0557, "method": "fdr_bh"}}), "One test survives (q = 0.3)", "b")[1], "Q_NOT_MATCHED")
    for junk in (10 ** 400, -10 ** 400, float("inf"), float("nan"), None, True, "", [], {}):           # no exception, not a candidate
        for res in ({"q": junk}, {"q": [0.0557, junk]}, {"q": {"sex": junk, "age": 0.0557}}):
            _audit(led(res), "sex does not survive correction (q = 0.056)", "b")
        assert _audit(led({"q": [0.0557, junk]}), "sex does not survive correction (q = 0.056)", "b")[0] == "CLEAN", junk
        assert _audit(led({"q": [0.0557, junk]}), "sex survives correction (q = 0.012)", "b")[0] == "STAT_MISMATCH_EXT", junk
    for text in ("The IQR = 3.2 days for age", "For age Q1 = 54 and Q3 = 71", "the freq = 0.5 of ward"):      # no q is stated
        assert _audit(led(by_col), text, "b")[0] == "CLEAN", text


BIND = {"columns": ["age", "discharge_to", "followup_7d"], "group_columns": ["readmit"], "computations": [
    {"id": "r1", "test": "rates_by_group", "variables": ["readmit", "discharge_to"],
     "args": {"column": "readmit", "group_column": "discharge_to"},
     "result": {"home": {"proportion": 0.11392, "n": 2098, "events": 239}, "snf": {"proportion": 0.19900, "n": 598, "events": 119}}},
    {"id": "m1", "test": "logistic_regression", "variables": ["readmit", "age", "discharge_to"], "args": {},
     "result": {"n": 2700, "terms": {"age": {"or": 1.0270, "ci_low": 1.0189, "ci_high": 1.0351, "p": 3.7e-11},
                                     "discharge_to[snf]": {"or": 1.9227, "ci_low": 1.5016, "ci_high": 2.4617, "p": 2.2e-7},
                                     "C(sex)[T.M]": {"or": 0.83, "ci_low": 0.67, "ci_high": 1.03, "p": 0.094}}}},
    {"id": "t1", "test": "welch_ttest", "variables": ["age", "readmit"], "args": {"column": "age", "group_column": "readmit"},
     "result": {"t": 8.276, "p": 1e-15, "d": 0.432, "mean_a": 70.656, "mean_b": 64.331, "group_a": "1", "group_b": "0", "n_a": 392}},
    {"id": "b1", "test": "benjamini_hochberg", "variables": ["age", "readmit"], "args": {"family": ["t1", "r1"]},
     "result": {"alpha": 0.05, "q": {"t1": 2e-15, "r1": 0.3}}},
    {"id": "e1", "test": "welch_ttest", "variables": ["age", "readmit"], "result": None, "error": "boom"},
]}


def _bind(text, cites, stated=None, strict=True):
    r = ba.run(BIND, [{"id": "k", "text": text, "cites": cites, "stated": stated or {}}], strict=strict)["claims"][0]
    return r


def test_bindings():
    """stated.at / stated.compare: a number is compared at the place the claim names, to its written digits."""
    snf = "discharge_to snf patients had readmit more often than discharge_to home patients (19.9% vs 11.4%)"
    at = {"snf.proportion": "19.9%", "home.proportion": "11.4%"}
    r = _bind(snf, "r1", {"at": at, "compare": [["snf.proportion", ">", "home.proportion"]]})
    assert r["verdict"] == "CLEAN" and r["bound"] == 2 and not r["unbound"], r
    # a wrong number, a swapped place, a wrong direction, a place that does not exist
    assert _bind(snf.replace("19.9", "21.9"), "r1", {"at": dict(at, **{"snf.proportion": "21.9%"})})["verdict"] == "VALUE_MISMATCH"
    assert _bind(snf, "r1", {"at": {"home.proportion": "19.9%", "snf.proportion": "11.4%"}})["verdict"] == "VALUE_MISMATCH"
    r = _bind("discharge_to snf: readmit 19.9%", "r1", {"at": {"snf.proportion": "19.9%"}, "compare": [["snf.proportion", "<", "home.proportion"]]})
    assert r["verdict"] == "SIGN_MISMATCH", r
    assert _bind("discharge_to snf: readmit 19.9%", "r1", {"at": {"snf.rate": "19.9%"}})["verdict"] == "VALUE_MISMATCH"
    # written digits: 0.199 is "19.9%", "20%", "0.20" and "0.199", not "19.8%" or "0.21"; counts with a comma; a bound
    for w, ok in (("19.9%", 1), ("20%", 1), ("0.20", 1), ("0.199", 1), ("19.9", 1), ("19.8%", 0), ("0.21", 0), ("<0.2", 1), (">0.2", 0)):
        assert (_bind("discharge_to snf readmit", "r1", {"at": {"snf.proportion": w}})["verdict"] == "CLEAN") == bool(ok), w
    assert _bind("discharge_to home n", "r1", {"at": {"home.n": "2,098"}})["verdict"] == "CLEAN"
    assert _bind("discharge_to home n", "r1", {"at": {"home.n": "2,089"}})["verdict"] == "VALUE_MISMATCH"
    # a key that holds dots or brackets; several numbers at one place; an interval bound that is wrong
    m = "discharge_to snf: odds ratio 1.92 (95% CI 1.50 to 2.46, p < 0.001) for readmit; age odds ratio 1.03 (p < 0.001)"
    mat = {"terms.discharge_to[snf].or": "1.92", "terms.discharge_to[snf].ci_low": "1.50", "terms.discharge_to[snf].ci_high": "2.46",
           "terms.discharge_to[snf].p": "<0.001", "terms.age.or": "1.03", "terms.age.p": "<0.001"}
    r = _bind(m, "m1", {"at": mat})
    assert r["verdict"] == "CLEAN" and not r["unbound"] and not flagged(r["flags"], "STAT_TERM_UNCLEAR"), r
    assert _bind(m.replace("1.50", "1.60"), "m1", {"at": dict(mat, **{"terms.discharge_to[snf].ci_low": "1.60"})})["verdict"] == "VALUE_MISMATCH"
    assert _bind("sex odds ratio 0.83", "m1", {"at": {"terms.C(sex)[T.M].or": "0.83"}})["verdict"] == "CLEAN"
    # a second record must be cited; an errored or unknown one fails
    two = {"at": {"snf.proportion": "19.9%", "t1:mean_a": "70.7"}}
    assert _bind("discharge_to snf readmit 19.9%; age mean 70.7", ["r1", "t1"], two)["verdict"] == "CLEAN"
    assert not flagged(_bind("discharge_to snf readmit 19.9%; age mean 70.7", ["r1", "t1"], two)["flags"], "MULTIPLE_CITATIONS")
    r = _bind("discharge_to snf readmit 19.9%; age mean 70.7", "r1", two)          # t1 is not cited
    assert r["verdict"] == "VARIABLE_MISMATCH" and any(x.startswith("VALUE_MISMATCH") for x in r["also"]), r
    assert _bind("discharge_to snf readmit 19.9%; mean 70.7", ["r1", "e1"], {"at": {"e1:mean_a": "70.7"}})["verdict"] == "VALUE_MISMATCH"
    # numbers left over are flagged with the places they fit; context and "column = value" are not findings
    r = _bind("age is higher with readmit = 1 (means 70.7 vs 64.3 years; t = 8.28) within 30 days", "t1")
    assert r["verdict"] == "CLEAN" and r["unbound"] == ["70.7", "64.3", "30"], r
    f = [x for x in r["flags"] if x.startswith("UNBOUND_NUMBERS")][0]
    assert "70.7 (fits mean_a)" in f and "30 (fits no value in t1)" in f, f
    r = _bind("age is higher with readmit = 1 (means 70.7 vs 64.3 years; t = 8.28) within 30 days", "t1",
              {"at": {"mean_a": "70.7", "mean_b": "64.3"}, "context": ["30"]})
    assert not r["unbound"] and r["context"] == ["30"] and not flagged(r["flags"], "UNBOUND_NUMBERS"), r
    assert _bind("age mean 72.7 with readmit", "t1", {"at": {"mean_a": "72.7"}})["verdict"] == "VALUE_MISMATCH"
    # a statistic bound to a place of the same name is read there by the paper's rule too
    assert _bind("age odds ratio 1.03 (p = 0.4)", "m1", {"at": {"terms.age.p": "0.4", "terms.age.or": "1.03"}})["verdict"] == "STAT_MISMATCH"
    # q keyed by computation id is read at the member the claim names; bound, it is compared exactly
    assert _bind("The age difference by readmit survives correction (q = 0.3)", "b1")["verdict"] == "STAT_MISMATCH_EXT"
    assert _bind("The age difference by readmit survives correction (q < 0.001)", "b1", {"at": {"q.t1": "<0.001"}})["verdict"] == "CLEAN"
    # a direction the words do not give is taken from compare, and flagged as such
    r = _bind("readmit differs by discharge_to: snf 19.9%, home 11.4%", "r1", {"at": at, "compare": [["snf.proportion", ">", "home.proportion"]]})
    assert r["verdict"] == "CLEAN", r
    # paper mode does not check bindings and says so; malformed fields are refused at the door or ignored
    r = _bind(snf, "r1", {"at": {"snf.proportion": "99%"}}, strict=False)
    assert r["verdict"] == "CLEAN" and flagged(r["flags"], "BINDINGS_NOT_CHECKED"), r
    assert ba.input_problems(BIND, [{"id": "k", "text": "x", "stated": {"at": ["snf"], "compare": "a>b", "context": "30"}}])
    for junk in (None, 5, True, "", [], {}, float("nan"), 10 ** 400, [1, 2], {"a": 1}):
        _bind("age mean 70.7 with readmit", "t1", {"at": {"mean_a": junk, "": "1", "t1:": "2", ":": "3"}, "compare": [["mean_a", ">", junk], [junk, "?", 1], [1, 2, 3]]})
    assert ba.result_paths(BIND["computations"][0]["result"])[0] == ("home.proportion", 0.11392)


def test_binding_edge_cases():
    """Edge cases of the bindings: each block is a defect that was fixed."""
    L = {"columns": ["bmi", "glucose", "readmit", "age", "sex"], "group_columns": ["smoker"],
         "level_aliases": {"smoker": {"1": 5}}, "aliases": {"glucose": ["blood sugar"]}, "computations": [
        {"id": "c1", "test": "welch_ttest", "variables": ["bmi", "smoker"], "args": {"column": "bmi", "group_column": "smoker"},
         "result": {"t": 4.1, "p": 0.003, "mean_a": 27.2, "mean_b": 25.1, "diff": -0.052, "ratio": 1.5}},
        {"id": "c2", "test": "describe", "variables": ["glucose"], "result": {"mean": 5.5, "n": 3000, "p": "0.031", "q": "<0.001"}},
        {"id": "m", "test": "logistic_regression", "variables": ["readmit", "age", "sex"],
         "result": {"terms": {"age": {"or": 1.03, "p": 0.001}, "sex[M]": {"or": 0.79, "p": 0.046}}}},
        {"id": "run:3", "test": "rate", "variables": ["readmit"], "result": {"proportion": 0.131, "n": 3000}},
        {"id": 7, "test": "rate", "variables": ["readmit"], "result": {"proportion": 0.131, "n": 3000}}]}

    def a(text, cites, stated=None):                        # (a scalar level alias no longer raises in strict mode)
        return ba.run(L, [{"id": "k", "text": text, "cites": cites, "stated": stated or {}}], strict=True)["claims"][0]
    # a number bound in a second record does not make the first record a computation about another column
    r = a("glucose is higher in smokers (t = 4.1, p = 0.003); n = 3000", ["c1", "c2"], {"at": {"c2:n": "3000"}})
    assert r["verdict"] == "VARIABLE_MISMATCH", r
    r = a("bmi is higher in smokers (27.2 vs 25.1); glucose mean 5.5", ["c1", "c2"],
          {"at": {"mean_a": "27.2", "mean_b": "25.1", "c2:mean": "5.5"}})
    assert r["verdict"] == "CLEAN" and flagged(r["flags"], "VARIABLES_FROM_OTHER_RECORD"), r
    # a statistic bound to another term than the one the words name is used, and said
    r = a("age is associated with readmit (p = 0.046)", "m", {"at": {"terms.sex[M].p": "0.046"}})
    assert flagged(r["flags"], "STAT_PLACE_DIFFERS"), r
    assert not flagged(a("age is associated with readmit (p = 0.001)", "m", {"at": {"terms.age.p": "0.001"}})["flags"], "STAT_PLACE_DIFFERS")
    # an id that holds a colon; a negative proportion as a percentage; a ratio as a percentage; a number kept as
    # text; "p < 0.001" written with its label; a number given as text in compare
    r = a("bmi is 27.2 in smokers; readmit rate 13.1%", ["c1", "run:3"], {"at": {"mean_a": "27.2", "run:3:proportion": "13.1%"}})
    assert r["verdict"] == "CLEAN" and not flagged(r["flags"], "MULTIPLE_CITATIONS"), r
    for path, w, ok in (("diff", "-5.2%", 1), ("diff", "−5.2%", 1), ("diff", "-5.2", 1), ("diff", "5.2%", 0), ("diff", "-6.2%", 0),
                        ("ratio", "150%", 1), ("ratio", "1.5", 1), ("ratio", "15%", 0), ("p", "p = 0.003", 1), ("p", "p < 0.01", 1),
                        ("p", "p < 0.001", 0), ("mean_a", "27.2", 1), ("mean_a", "27.2%", 1), ("mean_a", "0.272", 0)):
        assert (a("bmi in smokers", "c1", {"at": {path: w}})["verdict"] == "CLEAN") == bool(ok), (path, w)
    for w, ok in (("0.03", 1), ("0.031", 1), ("0.04", 0)):
        assert (a("glucose", "c2", {"at": {"p": w}})["verdict"] == "CLEAN") == bool(ok), w
    assert a("glucose", "c2", {"at": {"q": "<0.001"}})["verdict"] == "CLEAN"         # text with a bound stays text
    assert a("glucose", "c2", {"at": {"q": "0.001"}})["verdict"] == "VALUE_MISMATCH"
    assert a("glucose", "c2", {"compare": [["p", "<", "0.05"], ["p", ">", 0.01]]})["verdict"] == "CLEAN"
    assert a("glucose", "c2", {"compare": [["p", ">", "0.05"]]})["verdict"] == "SIGN_MISMATCH"
    assert a("glucose", "c2", {"compare": [["p", "<", "nope"]]})["verdict"] == "VALUE_MISMATCH"
    # a rate or count the record could give somewhere is still listed until it is bound; an integer id hides no
    # number; "column = 9.9" is a number, "column = 1" a level
    r = _bind("readmit was 11.4% for discharge_to snf and 19.9% (119 of 598) for discharge_to home", "r1")
    assert r["unbound"] == ["11.4%", "19.9%", "119", "598"], r
    f = [x for x in r["flags"] if x.startswith("UNBOUND_NUMBERS")][0]
    assert "11.4% (fits home.proportion)" in f and "19.9% (fits snf.proportion)" in f, f
    assert a("readmit rate 13.1% of 3000 and 7 more", 7, {"at": {"proportion": "13.1%"}})["unbound"] == ["3000", "7"]
    r = a("mean glucose = 9.9, with sex = 1, over 3,000 rows, glucose = 12.", "c2")
    assert r["unbound"] == ["9.9", "3,000"], r
    assert ba._split_ref("terms.age:sex.p", {"m": {}, "terms": {}}) == (None, "terms.age:sex.p")
    assert ba._split_ref(" run:3 : n", {"run": {}, "run:3": {}}) == ("run:3", " n")


def test_ledger_bad_input():
    try:
        import pandas as pd
        from ledger import Ledger
    except ImportError:
        return
    rows = [{"y": int((i * 7) % 10 < 3 + (i % 2)), "x": i % 9, "g": "ab"[i % 2], "one": 1.0, "twice": 2 * (i % 9)} for i in range(120)]
    rows += [{"y": 1, "x": 4, "g": "rare", "one": 1.0, "twice": 8}] * 3
    df = pd.DataFrame(rows)
    df["y12"] = df["y"] + 1
    L = Ledger(df, group_columns=[])
    assert "must be 0/1" in L.get(L.rates("y12", "g"))["error"]          # a mean of 1/2 codes is no proportion
    assert "must be 0/1" in L.get(L.rates("x", "g"))["error"]
    assert L.get(L.rates("y", "g"))["error"] is None
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        return
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for preds in (["x", "one"], ["x", "twice"]):                      # not identified: recorded as an error, no numbers
            for fit in (L.linear, L.logistic):
                assert "collinear" in L.get(fit("y", preds))["error"], preds
        c = L.get(L.logistic("y", ["g", "x"]))                            # the level "rare" has events only
    assert c["error"] or "did not converge" in c["result"]["warning"], c
    assert L.get(L.logistic("y", ["x"]))["result"].get("warning") is None


def test_followups():
    """A q given only as a field is compared; stated.direction against the claim's own word is not trusted."""
    assert _bind("The age difference by readmit survives correction", "b1", {"q": 0.3})["verdict"] == "STAT_MISMATCH_EXT"
    assert _bind("The age difference by readmit survives correction", "b1", {"q": 2e-15})["verdict"] == "CLEAN"
    for junk in (None, True, "", "x", [], float("nan"), 10 ** 400):
        _bind("The age difference by readmit survives correction", "b1", {"q": junk})
    txt = "age is lower in patients with readmit = 1 than with readmit = 0"
    assert _bind(txt, "t1")["verdict"] == "SIGN_MISMATCH"
    r = _bind(txt, "t1", {"direction": "higher"})          # the field says what the record says, the words do not
    assert flagged(r["flags"], "DIRECTION_UNCHECKED"), r
    assert _bind(txt.replace("lower", "higher"), "t1", {"direction": "higher"})["verdict"] == "CLEAN"


def test_exact_stats_gaps_and_report():
    """A statistic written with "=" must round from the record; a gap of two places binds; claims against the write-up."""
    t = "age is higher with readmit = 1 than with readmit = 0 (t = 8.28, d = {}, p {})"
    assert _bind(t.format("0.43", "< 0.001"), "t1")["verdict"] == "CLEAN"
    assert _bind(t.format("0.47", "< 0.001"), "t1")["verdict"] == "STAT_MISMATCH_EXT"       # inside the old 0.05 tolerance
    assert _bind(t.format("0.44", "< 0.001"), "t1")["verdict"] == "STAT_MISMATCH_EXT"       # 0.432 does not round to 0.44
    assert _bind(t.format("0.4", "< 0.001"), "t1")["verdict"] == "CLEAN"                     # fewer digits, still a rounding
    assert _bind(t.format("0.43", "≈ 1e-15"), "t1")["verdict"] == "CLEAN"                    # "about" is not a copy
    led = dict(BIND, computations=BIND["computations"] + [
        {"id": "x1", "test": "chi_square", "variables": ["readmit", "discharge_to"], "args": {}, "result": {"chi2": 1.02, "p": 0.7948}},
        {"id": "x0", "test": "chi_square", "variables": ["readmit", "discharge_to"], "args": {}, "result": {"chi2": 300.0, "p": 0.0}}])
    one = lambda text, cid: ba.run(led, [{"id": "k", "text": text, "cites": cid}], strict=True)["claims"][0]["verdict"]  # noqa: E731
    assert one("readmit is not associated with discharge_to (p = 0.79)", "x1") == "CLEAN"
    assert one("readmit is not associated with discharge_to (p = 0.80)", "x1") == "STAT_MISMATCH_EXT"
    assert one("readmit is not associated with discharge_to (p = 0.69)", "x1") == "STAT_MISMATCH_EXT"
    assert one("readmit is associated with discharge_to (p = 0.001)", "x0") == "CLEAN"       # a printed 0.0000
    r = _bind("discharge_to snf had the higher readmit rate", "r1", {"at": {"snf.proportion": "19.9%"}})
    assert r["verdict"] == "CLEAN" and flagged(r["flags"], "BOUND_NOT_IN_TEXT"), r
    assert not flagged(_bind("discharge_to snf readmit 19.9%", "r1", {"at": {"snf.proportion": "19.9%"}})["flags"], "BOUND_NOT_IN_TEXT")
    # a superlative that describes a number bound outside any group is no contrast of groups (omnibus rule)
    led["computations"][-2]["result"].update(min_expected=3.2667, d=0.43, groups={"snf": {"proportion": 0.199}})
    oneat = lambda text, at: ba.run(led, [{"id": "k", "text": text, "cites": "x1", "stated": {"at": at}}],  # noqa: E731
                                    strict=True)["claims"][0]["verdict"]
    for q in (", smallest expected count 3.3", "; the smallest of the expected counts is 3.3", " (smallest expected count: 3.3)"):
        assert oneat("readmit shows no association with discharge_to: chi-square p = 0.79" + q, {"min_expected": "3.3"}) == "CLEAN", q
        assert one("readmit shows no association with discharge_to: chi-square p = 0.79" + q, "x1") == "GROUP_MISMATCH", q
    assert oneat("readmit vs discharge_to: chi-square p = 0.79; largest d = 0.43", {"d": "0.43"}) == "CLEAN"
    for w in ("highest in snf at 19.9%", "the highest rate was 19.9% in snf", "snf had the highest rate 19.9%",
              "the largest rate, 19.9%, was in snf"):               # a number bound inside a group: still a contrast
        assert oneat("readmit by discharge_to: " + w + " (chi-square p = 0.79)", {"groups.snf.proportion": "19.9"}) == "GROUP_MISMATCH", w
    for w in ("highest in ward 3", "highest among patients over 65"):
        assert oneat("readmit by discharge_to: " + w + " (chi-square p = 0.79), smallest expected count 3.3",
                     {"min_expected": "3.3"}) == "GROUP_MISMATCH", w
    # an outcome stated in words only is carried as a comparison with the level
    sig = "readmit and discharge_to are significantly associated"
    assert oneat(sig, {}) == "CLEAN"                                   # nothing to read without the comparison
    assert ba.run(led, [{"id": "k", "text": sig, "cites": "x1", "stated": {"compare": [["p", "<", 0.05]]}}],
                  strict=True)["claims"][0]["verdict"] == "SIGN_MISMATCH"
    assert ba.run(led, [{"id": "k", "text": sig.replace("are", "are not"), "cites": "x1",
                         "stated": {"compare": [["p", ">=", 0.05]]}}], strict=True)["claims"][0]["verdict"] == "CLEAN"
    # d and t written without a sign fit a record whose sign comes from the order of the groups
    led["computations"].append({"id": "t9", "test": "ttest", "variables": ["age", "readmit"], "args": {},
                                "result": {"t": -5.2, "d": -1.636, "p": 1e-6}})
    dt = lambda at: ba.run(led, [{"id": "k", "text": "age vs readmit: d 1.64, t 5.2", "cites": "t9",  # noqa: E731
                                  "stated": {"at": at}}], strict=True)["claims"][0]["verdict"]
    assert dt({"d": "1.64", "t": "5.2"}) == "CLEAN" and dt({"d": "-1.64"}) == "CLEAN"
    assert dt({"d": "1.74"}) == "VALUE_MISMATCH" and dt({"p": "-1e-6"}) == "VALUE_MISMATCH"
    assert dt({"d": ["1.64", "-1.64"]}) == "CLEAN" and dt({"d": ["-1.64", "1.64"]}) == "CLEAN"     # each as written
    # only the statistic itself: a group named d, a coefficient's t and a gap keep their sign
    led["computations"][-1]["result"].update(means={"d": -0.5}, terms={"age": {"t": -5.2}})
    assert dt({"means.d": "0.5"}) == "VALUE_MISMATCH" and dt({"terms.age.t": "5.2"}) == "VALUE_MISMATCH"
    assert dt({"t - d": "3.56"}) == "VALUE_MISMATCH" and dt({"t - d": "-3.56"}) == "CLEAN" and dt({"t9:d": "1.64"}) == "CLEAN"
    # the superlative rule again: the number may end the sentence, stand in brackets or be given as a list
    for q, w in ((" smallest expected count 3.3.", "3.3"), (" smallest expected count (3.3)", "3.3"), (" smallest expected count 3.3", ["3.3"])):
        assert oneat("readmit shows no association with discharge_to: chi-square p = 0.79;" + q, {"min_expected": w}) == "CLEAN", q
    # a second superlative before the number, or a number bound in a second cited record, is still a contrast
    for w in ("highest in snf and smallest count 3.3", "snf highest smallest expected count 3.3"):
        assert oneat("readmit by discharge_to (chi-square p = 0.79): " + w, {"min_expected": "3.3"}) == "GROUP_MISMATCH", w
    two = lambda at: ba.run(led, [{"id": "k", "text": "readmit by discharge_to (chi-square p = 0.79): largest effect 1.64 in snf",  # noqa: E731
                                   "cites": ["x1", "t9"], "stated": {"at": at}}], strict=True)["claims"][0]["verdict"]
    assert two({"t9:d": "1.64"}) == "GROUP_MISMATCH" and two({"x1:p": "0.79"}) == "GROUP_MISMATCH"
    assert ba.run(led, [{"id": "k", "text": "readmit vs discharge_to: chi-square p = 0.79; largest d = 0.43", "cites": ["x1", "t9"],
                         "stated": {"at": {"x1:d": "0.43"}}}], strict=True)["claims"][0]["verdict"] == "CLEAN"
    assert ba.run(led, [{"id": "k", "text": "readmit and discharge_to", "cites": "x1", "stated": {"compare": [["p", "==", 0.7948]]}}],
                  strict=True)["claims"][0]["verdict"] == "CLEAN"
    # a written p with no comparison of it, and a size-only d, are flagged for the hand check
    fl = lambda st: " ".join(ba.run(led, [{"id": "k", "text": "age vs readmit: d 1.64, p = 0.000001", "cites": "t9",  # noqa: E731
                                           "stated": st}], strict=True)["claims"][0]["flags"])
    assert "OUTCOME_NOT_COMPARED" not in fl({"at": {"d": "1.64"}}) and "SIZE_ONLY" in fl({"at": {"d": "1.64"}})   # p far below any level
    oc = lambda st: " ".join(ba.run(led, [{"id": "k", "text": "readmit and discharge_to: an association was detected (p = 0.79)",  # noqa: E731
                                           "cites": "x1", "stated": st}], strict=True)["claims"][0]["flags"])
    assert "OUTCOME_NOT_COMPARED" in oc({}) and "OUTCOME_NOT_COMPARED" not in oc({"compare": [["p", ">=", 0.05]]})
    assert "SIZE_ONLY" not in fl({"at": {"d": "1.64"}, "compare": [["p", "<", 0.05]]}) and "SIZE_ONLY" not in fl({"at": {"d": "-1.64"}})
    # the comparison and the sentence's negation disagree: a flag; `context` beside `stated` is read
    ow = lambda text, cmp_: " ".join(ba.run(led, [{"id": "k", "text": text, "cites": "x1", "stated": {"compare": cmp_}}],  # noqa: E731
                                            strict=True)["claims"][0]["flags"])
    assert "OUTCOME_WORDING" in ow("readmit is associated with discharge_to", [["p", ">=", 0.05]])
    assert "OUTCOME_WORDING" in ow("no association of readmit with discharge_to was detected", [[0.05, ">", "p"]])
    assert "OUTCOME_WORDING" not in ow("no association of readmit with discharge_to was detected", [["p", ">=", 0.05]])
    assert "OUTCOME_WORDING" not in ow("readmit is associated with discharge_to", [["p", "<", 0.05]])
    assert "OUTCOME_WORDING" in ow("readmit is associated with discharge_to", None)            # record p 0.79, no comparison
    assert "OUTCOME_WORDING" not in ow("no association of readmit with discharge_to was detected", None)
    assert "OUTCOME_WORDING" not in ow("readmit vs discharge_to does not survive", [["p", "<", 0.05], ["b1:q.x1", ">=", 0.05]])
    cx = ba.run(led, [{"id": "k", "text": "readmit within 30 days vs discharge_to", "cites": "x1", "context": ["30"]}],
                strict=True)["claims"][0]
    assert cx["context"] == ["30"] and not any(f.startswith("UNBOUND") for f in cx["flags"])
    # a gap and a ratio of two places
    gap = "discharge_to snf had a readmit rate 8.5 points above discharge_to home, 1.75 times as high"
    at = {"snf.proportion - home.proportion": "8.5", "snf.proportion / home.proportion": "1.75"}
    r = _bind(gap, "r1", {"at": at})
    assert r["verdict"] == "CLEAN" and not r["unbound"], r
    assert _bind(gap.replace("8.5", "9.5"), "r1", {"at": dict(at, **{"snf.proportion - home.proportion": "9.5"})})["verdict"] == "VALUE_MISMATCH"
    assert _bind(gap, "r1", {"at": {"snf.proportion - nowhere": "8.5", "snf.n / snf.missing": "1"}})["verdict"] == "VALUE_MISMATCH"
    below = "discharge_to home had a readmit rate 8.5 points below discharge_to snf"       # the higher group goes first
    assert _bind(below, "r1", {"at": {"snf.proportion - home.proportion": "8.5"}})["verdict"] == "CLEAN"
    assert _bind(below, "r1", {"at": {"home.proportion - snf.proportion": "8.5"}})["verdict"] == "VALUE_MISMATCH"
    # a value alias names its column: a claim about discharge destination citing the age test
    la = dict(BIND, level_aliases={"discharge_to": {"home": ["sent home"]}})
    r = ba.run(la, [{"id": "k", "text": "Patients sent home were younger (t = 8.28)", "cites": "t1"}], strict=True)["claims"][0]
    assert r["verdict"] == "VARIABLE_MISMATCH", r
    # the claims against the write-up
    rep = "# Findings\n\n1. Age is **higher** in readmitted patients\n   (t = 8.28) [t1].\n\n2. Ward does not matter.\n3. Stay is longer [run_01].\n"
    claims = [{"id": "a", "text": "Age is higher in readmitted patients (t = 8.28)", "cites": "t1"},
              {"id": "b", "text": "Ward does not matter.", "cites": "r1"},
              {"id": "c", "text": "Age rises with readmission", "cites": "t1"},
              {"id": "d", "text": "Ward does not matter.", "cites": None}]
    got = ba.report_problems(rep, claims, ba.index_computations(BIND)[0])
    und = {"run_01": {"id": "run_01"}}                      # an id with an underscore, which is also an emphasis mark
    assert not ba.report_problems(rep, [{"id": "u", "text": "Stay is longer", "cites": "run_01"}], und)
    assert ba.report_problems(rep, [{"id": "u", "text": "Ward does not matter.", "cites": "run_01"}], und)
    assert set(got) == {"b", "c"} and got["b"][0].startswith("CITATION_NOT_IN_REPORT") and got["c"][0].startswith("CLAIM_TEXT_NOT_IN_REPORT"), got
    for junk in ("", "\n\n\n", "[[[((("):
        ba.report_problems(junk, claims + [{"id": "e", "text": None, "cites": ["t1"]}, {"id": "f"}], ba.index_computations(BIND)[0])


def test_followup_edge_cases():
    """Edge cases of the exact-statistic rule, gap bindings, value aliases and the write-up check."""
    t = "age is higher with readmit = 1 than with readmit = 0 (t = 8.28, p {})"
    # `stated` gives p as a bound: the words "p = 0.001" are not held to the record's digits
    assert _bind(t.format("= 0.001"), "t1", {"p": "<0.001"})["verdict"] == "CLEAN"
    # the mention the rules read is the one checked, not the first "t =" in the sentence
    assert _bind("age is higher at t = 3 days with readmit = 1 (t = 8.21)", "t1")["verdict"] == "STAT_MISMATCH_EXT"
    assert _bind("age is higher at t = 3 days with readmit = 1 (t = 8.28)", "t1")["verdict"] == "CLEAN"
    # a very small p is held to its own digits too
    led = dict(BIND, computations=BIND["computations"] + [
        {"id": "p9", "test": "pearson", "variables": ["age", "followup_7d"], "args": {}, "result": {"r": -0.3149, "p": 9e-10}},
        {"id": "p30", "test": "pearson", "variables": ["age", "followup_7d"], "args": {}, "result": {"r": -0.3149, "p": 1.23e-30}},
        {"id": "r2", "test": "rates_by_group", "variables": ["readmit", "followup_7d"], "args": {"column": "readmit", "group_column": "followup_7d"},
         "result": {"1": {"proportion": 0.10, "n": 10 ** 400}, "0": {"proportion": 0.15, "n": 0}, "pre - post": 0.5, "a / b": {"x": 2.0}}}])
    one = lambda text, cid, st=None: ba.run(led, [{"id": "k", "text": text, "cites": cid, "stated": st or {}}], strict=True)["claims"][0]  # noqa: E731
    assert one("age falls with followup_7d (r = -0.31, p = 9e-10)", "p9")["verdict"] == "CLEAN"
    assert one("age falls with followup_7d (r = -.315, p = 9.0 × 10⁻¹⁰)", "p9")["verdict"] == "CLEAN"
    assert one("age falls with followup_7d (r = -0.31, p = 1.2e-10)", "p9")["verdict"] == "STAT_MISMATCH_EXT"
    assert one("age falls with followup_7d (r = -0.31, p = 1.2e-30)", "p30")["verdict"] == "CLEAN"
    assert one("age falls with followup_7d (r = -0.31, p = 1.3e-30)", "p30")["verdict"] == "STAT_MISMATCH_EXT"
    # a key that itself holds " - " or " / ", in the cited record and in a second one
    assert one("x", "r2", {"at": {"pre - post": "0.5", "a / b.x": "2.0"}})["verdict"] == "CLEAN"
    assert one("x", ["r1", "r2"], {"at": {"r2:pre - post": "0.5", "r2:a / b.x": "2.0"}})["verdict"] == "CLEAN"
    # nothing is chained: a - b - c is refused, whichever way it would be read
    for w in ("-1619", "-1381"):
        r = one("x", "r1", {"at": {"snf.n - home.n - snf.events": w}})
        assert r["verdict"] == "VALUE_MISMATCH" and "two places" in r["reason"], r
    assert one("x", "r1", {"at": {"snf.n / home.n / snf.events": "33.9"}})["verdict"] == "VALUE_MISMATCH"
    # odd operands do not crash: a huge integer, a zero divisor, empty sides
    r = one("x", "r2", {"at": {"1.n / 0.proportion": "1", "1.proportion / 0.n": "1", " - ": "1", "a -  - b": "1", " / ": 2}})
    assert r["verdict"] == "VALUE_MISMATCH", r
    # the second record of a gap counts as bound: its columns are the claim's, and no MULTIPLE_CITATIONS
    r = one("readmit by discharge_to snf against followup_7d = 1: 9.9 points", ["r1", "r2"], {"at": {"snf.proportion - r2:1.proportion": "9.9"}})
    assert r["verdict"] == "CLEAN" and not flagged(r["flags"], "MULTIPLE_CITATIONS"), r
    # a value alias inside a phrase the ledger reads otherwise names nothing
    la = dict(BIND, level_aliases={"discharge_to": {"home": ["home", "sent home"]}}, aliases={"age": ["home visits"]})
    run1 = lambda L, text: ba.run(L, [{"id": "k", "text": text, "cites": "t1"}], strict=True)["claims"][0]["verdict"]  # noqa: E731
    assert run1(la, "home visits were higher with readmit = 1 (t = 8.28)") == "CLEAN"
    assert run1(la, "age was higher for those sent home (t = 8.28)") == "VARIABLE_MISMATCH"
    assert run1(dict(la, not_columns=["those sent home"]), "age was higher for those sent home (t = 8.28)") == "CLEAN"
    # the write-up: emphasis next to punctuation, a wrapped line that starts like a list item, the full stop a
    # clause is given, an id with an underscore or a regex character
    comps = {k: {"id": k} for k in ("t1", "run_01", "a+b", "c1")}
    rep = ("**Age**: `age` is higher in *readmitted* patients (t = 8.28,\n*p* < 0.001, mean gap\n-6.3 years, ratio\n"
           "1.1) [t1], and stay is longer [run_01].\n\n| stay | longer | a+b |\n\nWard does not matter.\n")
    ok = [{"id": "a", "text": "Age: age is higher in readmitted patients (t = 8.28, p < 0.001, mean gap -6.3 years, ratio 1.1).", "cites": "t1"},
          {"id": "b", "text": "stay is longer", "cites": "run_01"}, {"id": "c", "text": "| stay | longer |", "cites": "a+b"},
          {"id": "d", "text": "ward does not matter", "cites": None}]
    assert ba.report_problems(rep, ok, comps) == {}, ba.report_problems(rep, ok, comps)
    bad = ba.report_problems(rep, [{"id": "e", "text": "Ward does not matter.", "cites": "t1"}, {"id": "f", "text": "Age is lower", "cites": "t1"},
                                   {"id": "g", "text": "stay is longer", "cites": "c1"}], comps)
    assert [bad[k][0].split(":")[0] for k in "efg"] == ["CITATION_NOT_IN_REPORT", "CLAIM_TEXT_NOT_IN_REPORT", "CITATION_NOT_IN_REPORT"], bad
    for junk_claims in (None, 5, "x", [None, 3, {"id": 1, "text": 7, "cites": {"a": 1}}, {"text": "***", "cites": [["t1"]]}, {"text": "x", "cites": True}]):
        ba.report_problems(rep, junk_claims, comps)
    ba.report_problems(None, ok, comps)


def test_paths_cli():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "l.json"), "w") as f:
            json.dump(BIND, f)
        out = subprocess.run([sys.executable, os.path.join(HERE, "binding_audit.py"), os.path.join(d, "l.json"), "--paths", "m1"],
                             capture_output=True, text=True)
        assert out.returncode == 0 and "terms.discharge_to[snf].ci_low = 1.5016" in out.stdout, out
        out = subprocess.run([sys.executable, os.path.join(HERE, "binding_audit.py"), os.path.join(d, "l.json"), "--paths", "zz"],
                             capture_output=True, text=True)
        assert out.returncode == 1 and "Traceback" not in out.stderr


def test_ledger_recorders():
    try:
        import pandas as pd
        from ledger import Ledger
    except ImportError:
        return
    import random
    rnd = random.Random(3)
    rows = [{"y": int(rnd.random() < (0.15 + 0.2 * (g == "b") + 0.01 * x)), "g": g, "x": x, "f": rnd.choice([0, 1])}
            for g in "abc" for x in range(10) for _ in range(12)]
    L = Ledger(pd.DataFrame(rows), group_columns=["y"])
    cn = L.get(L.counts("g"))["result"]
    assert cn == {"n": 360, "counts": {"a": 120, "b": 120, "c": 120}} and L.get(L.counts("g", by="y"))["result"]["1"]["n"] > 0
    Lm = Ledger(pd.DataFrame({"v": [1, "1", 1.0, "x", None, True]}))              # values that print alike are added
    assert Lm.get(Lm.counts("v"))["result"] == {"n": 5, "counts": {"1": 4, "x": 1}, "missing": 1}
    assert "not found" in L.get(L.counts("nope"))["error"] and "not found" in L.get(L.counts("g", by="nope"))["error"]
    for bad in ({"aliases": ["dose"]}, {"aliases": "dose"}, {"level_aliases": ["a"]}, {"not_columns": "g-force"}):
        try:
            L.set_aliases(**bad)
            raise AssertionError(bad)
        except TypeError:
            pass
    assert L.maps == {}
    bh = L.get(L.bh([L.ttest("x", by="y"), L.correlation("x", "f")]))["result"]
    assert bh["n_survivors"] == len(bh["survivors"])
    L.set_aliases(aliases={"x": ["dose"]}, not_columns=["g-force"])
    assert L.maps["aliases"] == {"x": ["dose"]}
    with tempfile.TemporaryDirectory() as d0:
        L.save(os.path.join(d0, "l.json"))
        with open(os.path.join(d0, "l.json")) as fh:
            saved = json.load(fh)
        assert saved["aliases"] == {"x": ["dose"]} and saved["not_columns"] == ["g-force"]
    L.maps.clear()
    an = L.get(L.anova("x", by="g"))["result"]
    assert 0 <= an["eta_sq"] <= 1 and abs(an["eta_sq"] - an["F"] * 2 / (an["F"] * 2 + 357)) < 1e-9      # F*df1 / (F*df1 + df2)
    r = L.get(L.rates("y", "g"))["result"]
    assert set(r) == {"a", "b", "c"} and r["a"]["n"] == 120 and abs(r["a"]["proportion"] - r["a"]["events"] / 120) < 1e-12
    dsc = L.get(L.describe("x", by="g"))["result"]
    assert dsc["a"]["mean"] == 4.5 and dsc["a"]["missing"] == 0 and L.get(L.describe("x"))["result"]["n"] == 360
    t = L.get(L.ttest("x", by="y"))["result"]
    assert abs(t["diff"] - (t["mean_a"] - t["mean_b"])) < 1e-12
    cid = L.logistic("y", ["x", "g", "f"])
    c = L.get(cid)
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        assert c["error"] and "statsmodels" in c["error"]          # recorded, never hidden
        return
    assert c["error"] is None and set(c["result"]["terms"]) == {"intercept", "x", "g[b]", "g[c]", "f"}, c
    tb = c["result"]["terms"]["g[b]"]
    assert tb["ci_low"] < tb["or"] < tb["ci_high"] and c["result"]["reference"] == {"g": "a"}
    assert any(p.startswith("terms.g[b].or = ") for p in L.paths(cid))
    assert set(L.get(L.linear("x", ["g", "f"]))["result"]["terms"]) == {"intercept", "g[b]", "g[c]", "f"}
    # the audit reads the recorded model at the term the claim names, and a bound interval at its place
    with tempfile.TemporaryDirectory() as d:
        L.save(os.path.join(d, "l.json"))
        with open(os.path.join(d, "l.json")) as fh:
            led_ = json.load(fh)
    w = f"{tb['or']:.2f}"
    row = ba.run(led_, [{"id": "k", "text": f"g = b has an odds ratio of {w} for y", "cites": cid,
                         "stated": {"at": {"terms.g[b].or": w}}}], strict=True)["claims"][0]
    assert row["verdict"] == "CLEAN" and not row["unbound"], row


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
    print(f"{len(tests)} tests passed")
