#!/usr/bin/env python3
"""Write-time binding guard for an AI analysis agent (standard library only).

Copy this file together with binding_audit.py and paper_binding.py into one folder of your project; it
imports them from its own folder. It wraps binding_audit.audit_claim (the paper's rules, plus --strict
extensions) with what a guard needs around it: an engine-issued log, rejection messages with a remedy,
a retry budget with an exit, and the cost metrics the paper says to report.

    from guard import BindingGuard
    g = BindingGuard(columns=list(df.columns.drop(["HDF", "TWF"])), group_columns=["HDF", "TWF"])
    cid = g.record("ttest", {"column": "Torque_Nm", "group_column": "HDF", "group_a": 1, "group_b": 0},
                   {"t": 5.31, "p": 2.4e-07, "means": {"1": 52.1, "0": 39.8}})
    ...                                                     # record every tool call; use the returned id
    res = g.check(findings)   # findings: [{"id", "text", "cites", "supported", "stated": {...}}, ...]
    if not res["accepted"]:
        send_back_to_agent(res["messages"])                 # the agent retries
    g.finalize(findings)      # when the retries are spent: still-failing claims become supported=false
    g.metrics(findings)                                     # claims made, rejected, withdrawn, claim-free

Recording: give each call its column arguments (column / group_column / col_a / col_b, or variables=[...]
for formula tools). For a two-group test also give the groups and their means, so the direction of a claim
("higher in HDF") can be checked: result "means": {level: mean} for the two groups, and/or args group_a /
group_b with a signed t (t > 0: group_a higher). A failed call is recorded with error="..." and result None.

Limits (keep this list with the guard). An accepted claim passed a screen; it is not certified true. The
guard does not check: direction for F, chi2 or rates, or direction words outside a short list (higher, lower,
greater, smaller, larger, elevated, reduced, longer, shorter...; not "more", "less", "above", "below"); which
label value a claim means when the record only names the label column; causal wording; whether the right
test was run or its assumptions hold; numbers the record does not hold (an effect size beside a bare t and p);
more than one cited id per claim. A claim that mixes a direction word with how often the outcome occurs
("fewer HDF failures at higher torque") is rejected as DIRECTION_UNCHECKED: say which group's mean is higher.
If the same rules gate the writing and score the result, a low defect rate afterwards is expected by
construction: have an independent reader sample the accepted claims.

Policy (change in the constructor):
  strict=True                reject the --strict classes too (wrong sign, t/F/chi2/d off, wrong group)
  reject_disengaged=True     a supported claim naming no dataset column is rejected (name the column or
                             withdraw); the paper's rule would let it pass unchecked
  require_direction=True     a "higher"/"lower" claim citing a two-group test is rejected when the record
                             shows the opposite (also with strict=False), when the record cannot show the
                             direction (no means, no group order), or when the guard cannot tell which group
                             the claim means or the direction is negated; a correlation claim that states no r
                             is rejected when its words say the opposite of the recorded sign
  max_rejections=2           after this many rejections of the same claim the message offers the exit
  force_withdraw=False       if True, a claim over the budget is marked supported=false automatically.
                             The budget is counted per claim "id" (else per position in the list), so give
                             claims stable ids if the agent may reword them between retries.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import binding_audit  # noqa: E402

REMEDY = {
    "MISSING": "cite the id of the computation behind this claim, or run it now and cite the new id",
    "ERRORED": "the cited call failed; rerun it with valid arguments and cite the new id",
    "VARIABLE_MISMATCH": "cite the call that used the variables you name, run it, or rewrite the claim to "
                         "name the variables the cited call used",
    "STAT_UNVERIFIABLE": "the cited call records no statistic; cite a test that does, or remove the number",
    "STAT_MISMATCH": "copy the statistic from the cited record",
    "SIGN_MISMATCH": "the recorded direction is the opposite; fix the sign and the direction words",
    "STAT_MISMATCH_EXT": "copy t, F, chi2 or d from the cited record",
    "GROUP_MISMATCH": "cite a test that compares the group the claim is about",
    "UNCHECKED": "name the dataset column the claim is about, or record the cited call's columns, so it can be "
                 "checked",
    "DIRECTION_UNCHECKED": "state one direction plainly and name the group as the record does ('higher in HDF', "
                           "'lower in non-HDF', 'higher in Type L'); if the record holds no group means, record "
                           "them; or drop the direction word",
}


class BindingGuard:
    def __init__(self, columns, group_columns, derived=None, aliases=None, strict=True,
                 reject_disengaged=True, require_direction=True, max_rejections=2, force_withdraw=False):
        self.ledger = {"columns": list(columns), "group_columns": list(group_columns),
                       "derived": dict(derived or {}), "computations": []}
        if aliases:
            self.ledger["aliases"] = dict(aliases)
            bad = binding_audit.alias_problems(self.ledger)
            if bad:
                raise ValueError("alias problems: " + "; ".join(bad))
        self.strict, self.reject_disengaged, self.require_direction = strict, reject_disengaged, require_direction
        self.max_rejections, self.force_withdraw = max_rejections, force_withdraw
        self.rejections: dict[str, int] = {}
        self.history: list[dict] = []        # one entry per check: claim id, verdict, final state
        self._n = 0

    # -- the log: ids are issued here, never by the model
    def record(self, test: str, args: dict, result=None, error=None, variables=None) -> str:
        self._n += 1
        cid = f"tc_{self._n:05d}"
        if isinstance(args, str):                       # some tool logs keep arguments as a JSON string
            args = binding_audit._args({"args": args})
        row = {"id": cid, "test": test, "args": dict(args or {}), "result": result, "error": error}
        if variables:
            row["variables"] = list(variables)
        self.ledger["computations"].append(row)
        return cid

    def describe(self, cid) -> str:
        if isinstance(cid, (list, tuple)):
            cid = cid[0] if cid else None
        for c in self.ledger["computations"]:
            if c["id"] == str(cid):
                vs = binding_audit.computation_variables(c)
                return f"{cid} ran {c.get('test')} on {vs} -> {c.get('result') if not c.get('error') else c['error']}"
        return f"{cid} is not in the log"

    def _verdict(self, r: dict) -> str:
        """audit_claim's verdict plus the guard's own policies (unchecked variables or direction)."""
        if r["verdict"] != "CLEAN":
            return r["verdict"]
        if self.reject_disengaged:
            for x in r["flags"]:
                if x.startswith("VARIABLE_CHECK_DISENGAGED"):
                    r["reason"] = x.split(": ", 1)[1]            # names the claim or the record, whichever lacks columns
                    return "UNCHECKED"
        if self.require_direction:
            for name, verdict in (("DIRECTION_DIFFERS", "SIGN_MISMATCH"), ("DIRECTION_CHECK", "SIGN_MISMATCH"),
                                  ("DIRECTION_UNCHECKED", "DIRECTION_UNCHECKED")):
                for x in r["flags"]:
                    if x.startswith(name):
                        r["reason"] = x.split(": ", 1)[1]
                        return verdict
        return "CLEAN"

    # -- the gate
    def check(self, findings: list[dict]) -> dict:
        comps, _ = binding_audit.index_computations(self.ledger)
        messages, withdrawn, pending = [], [], 0
        for pos, f in enumerate(findings):
            if not f.get("supported", True):
                continue
            r = binding_audit.audit_claim(f, self.ledger, comps, strict=self.strict)
            verdict = self._verdict(r)
            key = str(f.get("id") or f"claim#{pos + 1}")
            if verdict == "CLEAN":
                self.history.append({"claim": key, "verdict": "CLEAN", "flags": r["flags"]})
                continue
            self.rejections[key] = self.rejections.get(key, 0) + 1
            n = self.rejections[key]
            seen = self.describe(f["cites"]) if f.get("cites") else "no citation"
            msg = (f"REJECTED claim {key!r}: {verdict}: {r['reason'].rstrip('.')}. Cited: {seen}. "
                   f"Fix: {REMEDY.get(verdict, 'correct the claim against its record')}.")
            if n >= self.max_rejections:
                if self.force_withdraw:
                    f["supported"] = False
                    withdrawn.append(key)
                    msg += " Rejection budget used up: the claim is now marked supported=false."
                else:
                    pending += 1
                    msg += (" This claim has been rejected repeatedly: apply the fix, or mark it "
                            "supported=false (it will be reported as withdrawn).")
            else:
                pending += 1
            messages.append(msg)
            self.history.append({"claim": key, "verdict": verdict, "rejection": n,
                                 "withdrawn": key in withdrawn})
        return {"accepted": pending == 0, "messages": messages, "withdrawn": withdrawn, "findings": findings}

    # -- the hard exit: end the retry loop
    def finalize(self, findings: list[dict]) -> dict:
        """Run the gate once more and mark every supported claim that still fails as supported=false.

        Call this when the retry budget is spent, so the loop always ends. Returns the check result; the
        withdrawn claims are listed there and counted by metrics()."""
        comps, _ = binding_audit.index_computations(self.ledger)
        withdrawn = []
        for pos, f in enumerate(findings):
            if not f.get("supported", True):
                continue
            r = binding_audit.audit_claim(f, self.ledger, comps, strict=self.strict)
            verdict = self._verdict(r)
            key = str(f.get("id") or f"claim#{pos + 1}")
            if verdict != "CLEAN":
                f["supported"] = False
                withdrawn.append(key)
                self.history.append({"claim": key, "verdict": verdict, "withdrawn": True, "by": "finalize"})
            else:                                # counted by metrics() even if check() never saw this claim
                self.history.append({"claim": key, "verdict": "CLEAN", "flags": r["flags"]})
        return {"accepted": True, "messages": [], "withdrawn": withdrawn, "findings": findings}

    # -- what the paper says to report alongside the defect rate
    def metrics(self, findings: list[dict] | None = None) -> dict:
        claims = {h["claim"] for h in self.history}
        rejected = {h["claim"] for h in self.history if h["verdict"] != "CLEAN"}
        withdrawn = {h["claim"] for h in self.history if h.get("withdrawn")}
        out = {"claims_checked": len(claims), "claims_ever_rejected": len(rejected),
               "claims_withdrawn_by_guard": len(withdrawn), "rejections_total": sum(self.rejections.values())}
        if findings is not None:
            sup = [f for f in findings if f.get("supported", True)]
            out.update({"claims_final_supported": len(sup),
                        "claims_final_unsupported": len(findings) - len(sup),
                        "run_has_no_supported_claim": not sup})
        return out


if __name__ == "__main__":
    g = BindingGuard(columns=["Air_temperature_K", "Process_temperature_K", "Tool_wear_min", "Torque_Nm"],
                     group_columns=["HDF"])
    c1 = g.record("correlation", {"col_a": "Air_temperature_K", "col_b": "Process_temperature_K"},
                  {"r": 0.876, "p": 1e-30})
    c2 = g.record("ttest", {"column": "Torque_Nm", "group_column": "HDF", "group_a": 1, "group_b": 0},
                  {"t": 5.31, "p": 2.4e-07, "means": {"1": 52.1, "0": 39.8}})
    findings = [
        {"id": "k1", "text": "Process temperature and tool wear are strongly correlated (r = 0.876)", "cites": c1},
        {"id": "k2", "text": "Torque is higher in HDF failures (Welch t = 5.31, p < 0.001)", "cites": c2},
        {"id": "k3", "text": "Calibration drift contributes to failures (p < 0.001)", "cites": c2},
        {"id": "k4", "text": "Torque is lower in HDF failures (t = 5.31)", "cites": c2},
    ]
    for _ in range(2):
        res = g.check(findings)
        if res["accepted"]:
            break
        print("\n".join(res["messages"]))
    else:
        print("retry budget spent; withdrawn:", g.finalize(findings)["withdrawn"])
    print(g.metrics(findings))
