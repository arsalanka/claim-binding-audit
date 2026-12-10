# Enforcing the binding check inside an AI analysis agent

For users who build agents that run statistics with tools and write findings.

## Requirements
- Every tool call is logged with its arguments and full (unrounded) result under a stable id issued by the
  engine, not by the model. Resolve ids against the log; never accept an id because it has the right format.
- The findings artifact has a structured list of claims, each with a `supported` flag and the cited id.

## The guard
At the moment the agent writes its findings:
1. Use `scripts/guard.py` (copy it with `binding_audit.py` and `paper_binding.py` into one folder; it imports
   them from its own folder). `BindingGuard.record(test, args, result, error)` issues the id for each tool call;
   `check(findings)` runs `binding_audit.audit_claim` (strict by default) on each supported claim and rejects
   any verdict other than CLEAN. Each log row needs its columns, either as `variables` or as column arguments
   under `args` (the script reads both); a tool that takes a formula string (`"y ~ x"`) needs
   `variables=[...]` passed to `record`, and the ledger needs `columns` and `group_columns`; otherwise the
   variable rule cannot engage. For a two-group test record the two group means in the result
   (`"means": {"1": 84.0, "0": 61.0}`), or `group_a`/`group_b` in the arguments with a signed t (t > 0: group_a
   higher), so "higher"/"lower" is checked; by default the guard rejects a directional claim when the record
   cannot show the direction or the guard cannot tell which group the claim means (the message says how to
   reword it). A claim whose variable check is disengaged (it names no dataset column, or its cited row
   records no subject column) passes the paper's rule; the guard rejects it by default
   (`reject_disengaged=True`). With that option off, log such claims as unchecked.
2. If any verdict is not CLEAN, reject the write with a message that names the claim and a concrete remedy
   ("cites tc_x, which computed corr(Air_temperature_K, Process_temperature_K); cite the call over Tool_wear_min
   or run it").
3. Let the agent retry. If the same rejection repeats, offer the exit: mark the claim `supported = false`.
   When the retry budget is spent, call `finalize(findings)`: every claim that still fails is marked
   `supported = false`, so the loop always ends, and `metrics()` counts it as withdrawn.
4. Also reject supported claims that cite no id; `guard.py` does (class MISSING). The paper's guard skipped
   these and the offline scanner then counted them MISSING.

## Measure the cost, not only the benefit
In the paper, configurations with more checks produced fewer supported claims, and the full set of checks
more runs with no supported claim (most of it from the abstention check; for the binding check alone no rise was
detected, though a rise of up to 12 percentage points was not ruled out). A run that claims nothing counts as "no defect",
so the defect rate can fall without any claim being corrected. Track, per run: claims made, claims withdrawn
through the exit, runs with no supported claim, failed runs, and — where ground truth exists — whether the
true drivers were found.

## Know what the guard shares with the audit
If the same rules gate the writing and score the result, a near-zero defect rate afterwards is expected by
construction. It shows the rule is enforced, not that the reports became more trustworthy. Use an independent
reader (a human sample or a separate judge model) to check that.

## Trace what happened to rejected claims
Log each rejection and the claim's final state: corrected (now cites the right call), rewritten, marked
unsupported, or dropped. A run that ends with no defect is not the same as a run whose defects were corrected;
in the paper, strict repairs of rejected claims were few.
