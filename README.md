# claim-binding-audit

A skill for Claude that checks whether each statistical claim in an analysis is backed by the computation it
cites: the right variables, the right groups, the right statistic, the right direction. A claim can cite a
real, finished computation and still be wrong; this skill looks for that.

It has two uses:

- **Audit a report.** Give it a report whose findings cite tool calls, notebook cells or run ids, plus the
  log or data behind it. It tells you which findings hold.
- **Write findings you can trust.** While Claude analyses a dataset, every computation is recorded in a
  ledger, every finding cites a record, and the audit runs before the write-up is finished.

## Install

Claude Code: unpack the skill into your skills folder.

```bash
git clone https://github.com/arsalanka/claim-binding-audit.git
cp -R claim-binding-audit/claim-binding-audit ~/.claude/skills/
```

Or download `claim-binding-audit.skill` from the Releases page and add it where your Claude app accepts
skill files.

The scripts need Python 3.8 or later. The audit itself has no dependencies; the ledger helper for running
analyses needs pandas and scipy (statsmodels for regressions).

## Use

Ask in your own words, for example:

- "Our agent wrote this report and cites its tool calls. Do the findings hold up?"
- "Look at sales.csv, work out what drives churn, and write up the findings for the board."

The skill writes a ledger of computations, a claims file, an audit table and a review. Run the scripts
directly if you prefer:

```bash
python3 claim-binding-audit/scripts/binding_audit.py ledger.json claims.json --strict --report findings.md
```

## What the script checks

| Verdict | Meaning |
|---|---|
| MISSING | The claim cites no computation, or one that does not exist. |
| ERRORED | The cited computation failed. |
| VARIABLE_MISMATCH | The cited computation used other columns than the claim names. |
| STAT_UNVERIFIABLE / STAT_MISMATCH | A stated statistic is absent from the record, or differs from it. |
| SIGN_MISMATCH, VALUE_MISMATCH, GROUP_MISMATCH | Strict mode: wrong direction, a bound number that the record does not hold, a comparison the cited test does not make. |
| CLEAN | No implemented rule found a defect. A screening result, not a certificate. |

The rest (causal wording, leakage, test choice, multiple testing) is a guided hand check in `SKILL.md`.

## What it does not do

Read `claim-binding-audit/references/blind_spots.md` before relying on it. In short:

- CLEAN does not mean true. It means the claim agrees with the computation it cites.
- The link between a sentence's numbers and places in a record is written by the agent; the script checks
  the number is there, not that the place is what the sentence means. A person should read the binding table.
- The everyday words a report uses for columns are mapped by the agent. A person should confirm that map.
- Whether a sentence calls a result significant is not read; two flags point a person at likely slips.

## Evidence so far

Tested by the author with Claude Sonnet and Haiku on one synthetic audit task, one synthetic analysis
task and two public datasets, graded by a stronger model. On the synthetic tasks the last round scored 15 of
15 (audit) and 11 to 12 of 12 (analysis). It has not yet been tried by independent users on their own
reports. Reports of failures are welcome as issues.

## Tests

```bash
python3 -B claim-binding-audit/scripts/test_scripts.py
```

## Background

The rules marked as the paper's come from: Karamat, M. A. (2026). *Grounded but Wrong: A Claim–Computation
Binding Audit for Spoofable Provenance in Agentic Statistical Analysis*. Accepted, Information (MDPI).

## Licence

MIT. See `LICENSE`.

## Author

Muhammad Arsalan Karamat, Independent Researcher.
