---
name: claim-binding-audit
description: >-
  Check that every statistical claim in a data analysis is backed by the computation it cites — right variables, right groups, right statistic, right test — not just that it "has a source". Use this whenever the user (or an AI agent) is doing or reviewing a statistical, root-cause, A/B, quality (DMAIC/Six Sigma) or data-science analysis and wants findings they can trust: verifying an agent's or colleague's report, auditing a notebook, asking "is this conclusion supported?", or building an agent that must not cite the wrong numbers. Load it too, next to whichever skill does the computing, for any analysis that ends in written findings others will act on: "what drives X", "which factors differ", a memo, write-up or presentation of results for a committee, team or client. Also use it when a report cites tool calls, cells or run ids as evidence, even if the user only asks to "double-check the results".
---

# Claim–computation binding audit

Based on Karamat (2026), *Grounded but Wrong: A Claim–Computation Binding Audit for Spoofable Provenance in
Agentic Statistical Analysis* (accepted, Information, MDPI). Its central point: **a claim can cite a real, finished
computation and still be wrong.** In the paper's illustrative example (a small development corpus, not a
prevalence estimate) every citation resolved, yet 12 of 23 claims were defective. A typical case: "Process
temperature and tool wear are strongly correlated (r = 0.876)", citing a real correlation of 0.876 that was
computed between *air* temperature and process temperature. The number was genuine; the variables were not.
Checking that evidence *exists* does not catch this. Checking the claim *against what the evidence computed* does.

Two modes; use whichever fits, often both.

- **Mode A, while doing an analysis:** log every computation and make every claim cite one, so the write-up
  can be checked at all.
- **Mode B, auditing a finished analysis:** rebuild the ledger, extract the claims, classify each, and report
  what the rules could not check.

In the commands below, `<skill-dir>` is this skill's folder.

## Mode A: work so that claims can be checked

1. **Give every computation an id and keep its record**: test name, the exact variables and groups it used,
   and the full, unrounded result (p, r, d, t, group means…) or the error. In Python, compute through
   `scripts/ledger.py` (needs pandas and scipy; put `<skill-dir>/scripts` on `sys.path`, then
   `from ledger import Ledger`): `L = Ledger(df, group_columns=[...])`, then `L.ttest(col, by=label)`,
   `L.correlation(x, y)`, `L.anova(col, by=label)` (records `F`, `p`, `eta_sq`, `means`), `L.chi_square(a, b)`, `L.fisher(a, b)`,
   `L.rate(outcome, where=...)`, `L.rates(outcome, by=label)` (the rate at every level, one record),
   `L.describe(col, by=label)` (mean, sd, median, n, missing), `L.counts(col, by=label)` (rows per value), `L.logistic(outcome, predictors)` and
   `L.linear(outcome, predictors)` (need statsmodels; each term records its coefficient, 95% interval and p, and for
   `logistic` its odds ratio), `L.custom(test, columns, fn)` for anything else (`fn` returns a dict of named
   numbers), `L.derive(name, values, sources=[...])`, `L.bh(ids)` (records `q` by id, `survivors` and `n_survivors`), `L.set_aliases(aliases=..., level_aliases=...,
   not_columns=...)` for the word maps of Mode B step 1, and `L.save("ledger.json")`. `L.paths(id)` lists the
   names a record holds (a t-test: `t`, `p`, `d`, `mean_a`, `mean_b`, `diff`, `n_a`, `n_b`). It issues the
   ids and records everything itself, and `L.cite(id)` gives a sentence fragment copied from the record, so
   numbers are never retyped. Outside Python, a list of records appended after each call is enough. The
   checks need the call's arguments and results, not just proof that it ran.
2. **Every finding cites one id, and the id must exist in the log.** An id that merely looks right is not a
   citation. A finding with no computation behind it is an open hypothesis: label it so, or compute it now.
   Keep the ids in the delivered write-up (for example "(c012)") and name the log file, so a reader can trace
   every number; do not drop them when rewriting the text.
3. **Write claims with the dataset's column names and the explicit comparison** ("Systolic_bp is higher in
   smokers than in non-smokers"). Synonyms, abbreviations and mechanism stories ("mechanical stress",
   "lifestyle factors") cannot be checked against the record, by a rule or by a reader.
4. **Copy numbers from the record, including the sign.** Say "inverse" or "lower" when r or the mean
   difference is negative. Do not state a quantity (effect size, %, "3×") the record does not hold; compute it
   first. A cut-off or rule you chose yourself is labeled as such, with where it came from: name the outside
   source (a datasheet, a spec, a published rule; "domain knowledge" alone is not a source) and say so if you
   could not open it to check, or say it was picked by a search and how many candidates were tried. Numbers
   in recommendations (ratios, thresholds) come from the ledger like any other.
5. **Use a test that fits the counts, and state weak evidence weakly.** A chi-square p needs every expected
   count ≥ 5: `ledger.py` records `min_expected` and warns; on a 2x2 table use `L.fisher(a, b)` and cite that.
   A non-significant test shows no detected association, nothing more: write "no association detected
   (p = 0.11, 39 events)", never "has no effect". "Only through X", "explained by X", "independent of Y" are
   claims of their own (mediation, adjustment) and need a computation that tests them, such as a model with
   both terms; otherwise leave them out. With few events (tens), say so next to the numbers.
6. **Say "is associated with", not "causes" or "drives"**, unless the design supports causation. This holds
   for the title, headings and summary bullets too; a caveat at the end does not fix a causal headline.
   "Key driver", "strongest driver", "root cause" are causal too; write "the largest association (d = 1.09)".
   A ranking word (strongest, largest, main, top) must agree with the effect sizes you report: rank by one
   stated measure (for example |d|) and say which.
7. **Apply the hygiene checks** in `references/analysis_hygiene.md` (strong effects tested, no target
   leakage, no confident single cause without a large effect, multiple-comparison correction, actions tied to
   drivers).
8. **Before finalizing, run Mode B on your own write-up**, and make any self-check sentence true. Every
   sentence that cites an id or states a number goes into `claims.json`, the summary bullets and title
   included, so every id the summary cites is an id an audited claim cites. Before writing "every number is
   cited", go through the write-up's numbers and confirm each one is in the ledger; list the ones that are
   not (descriptive rates, derived ratios) instead of claiming full coverage. If the audit reports a
   disengaged variable check, an unchecked direction or a record warning, say so rather than "0 flags".

## Mode B: audit a finished analysis

1. **Build the ledger.** If the analysis used `ledger.py`, its `ledger.json` is ready. If an agent or tool
   wrote a JSON log, convert it without retyping anything:
   `python3 <skill-dir>/scripts/log_to_ledger.py log.json data.csv --groups LABEL1,LABEL2 -o ledger.json`
   (add `--derived name=src1+src2` for built features; without `--groups` it proposes label columns for you
   to confirm, and it warns about columns the log names that the data lacks). Otherwise write
   `ledger.json` by hand in the format documented at the top of `scripts/binding_audit.py`. If no log exists, recompute
   the cited statistics from the data and record those, and say in the report that you did. Rules that make the
   check work:
   - `columns`: the dataset's feature columns. `group_columns`: the target and class or label columns (and any
     column used only to split groups). Both are required.
   - Each computation's `variables` lists every column it used, *including* the grouping column (a t-test of
     Systolic_bp by smoker has `["Systolic_bp", "smoker"]`). Copy what the log records; do not tidy it up.
   - `log_to_ledger.py` infers the log's fields (id, arguments, result, error, test) from their values, not
     their names, prints the fields it chose and stores them under `log_fields`. This is a guess: check the
     printed line, and if a field is wrong (a status read as the test, a second unique field read as the id)
     correct the ledger by hand. It also records `id_columns` (unique on every row; integer or text): such a
     column binds a claim only when the claim writes its exact name or an alias you declare, so "3,000
     patients" does not bind `patient_id`. A measured integer column can be unique on every row too (a time
     index, a small dataset): remove it from `id_columns`.
   - A feature built from other columns (a temperature gap, a ratio) goes in `derived` with its source columns.
   - Keep results unrounded where the log has them.
   - **Your own recomputations are claims too.** When you recompute something to check a claim, do it through
     `ledger.py` (or log it) and cite that id in your review, so the reader can see what you computed. Use the
     standard definitions: Cohen's d is the pooled-SD d, (mean_a − mean_b) / sqrt(((n_a−1)s_a² + (n_b−1)s_b²) /
     (n_a+n_b−2)), which `ledger.py` records for every t-test. Before calling a stated number wrong, recompute
     it this way and treat a difference within rounding (0.02 for r, 0.05 for d) as agreement. An unweighted
     or different-SD formula can give a noticeably different d for the same data.
   - **Every number your review adds must come from a saved file.** Rates, counts, contrasts you ran to check a
     claim: compute them in the saved script or ledger, not in a scratch command. Before finishing, go through
     the numbers you added and confirm each one is printed by a saved file; compute or remove the rest. A rate
     or share you divide yourself from two logged counts is an added number too.
   - **Map synonyms before the first audit run (required).** Read the report and the column list, and put
     every phrase the report uses for a column under `aliases`, copied from the report's wording
     (`{"bmi": ["body mass index"], "followup_7d": ["7-day follow-up"]}`). Each phrase gets one column, chosen
     from what the phrase means, never from what the cited computation used. Write the map before you see
     any verdict: an alias added to make a failing claim pass hides a wrong-variable error. If the audit
     lists claims whose variable check did not run, an alias may be added for a phrase the map missed; say
     so in the review. Always write `--json audit.json` and rerun to the same file: `audit.md` then lists
     every alias added or removed since the first run, and explain each one in the review. Never add an alias for a claim that got VARIABLE_MISMATCH. `audit.md` prints the
     alias table; on a phrase given to two columns, an empty phrase, or a phrase that reads as a column's
     name, the script exits non-zero: do not use the verdicts until the map is fixed. Do the same for the
     values of category columns under `level_aliases`, so the direction of a comparison can be checked:
     `{"discharge_to": {"snf": ["skilled nursing facility"], "home": ["sent home"]}, "followup_7d": {"1":
     ["received a 7-day follow-up"], "0": ["no follow-up"]}}`; use the values exactly as the data holds them.
     When a person is there to ask, show them the alias, value-alias and `not_columns` tables before the
     first run and take their corrections; otherwise say in the review that nobody confirmed the maps.
     If a word in the report matches a column by accident ("3,000 discharges" means patients, not
     `discharge_to`), list it under `not_columns` (`["discharges"]`) so it is not read as that column; the
     same goes for a column a sensitivity model leaves out ("without HbA1c"). Same
     rule: before any verdict, never to clear a VARIABLE_MISMATCH. A claim whose columns change because of
     the mask is flagged NOT_COLUMNS_APPLIED; check it by hand.
     Columns that are common
     English words (`group`, `type`, `level`…) are matched only when marked as a column (backticks, quotes,
     "the type column", "by type"); the audit flags each one it ignored.
2. **Extract the claims.** Each finding that asserts something about the data (the sentences that share one
   citation stay together) becomes an entry in `claims.json`
   (a JSON list) with its exact text, copied, not paraphrased (the variable check reads the words), and the
   id it cites (null if none):
   `{"id": "k1", "text": "Systolic_bp is higher in smokers (t = 4.1, p = 0.003)", "cites": "c001", "stated": {"t": 4.1, "p": 0.003, "p_op": "=", "test": "welch t-test", "direction": "higher"}}`
   Fill `stated` with every number the sentence asserts (p with its operator, r or effect size, d, t, F, chi2, or (odds ratio),
   the test it names) and, for a comparison of two groups, `"direction": "higher"` or `"lower"` as the claim
   says it.

   **Bind every other number to its place in the record (required in strict mode).** The script reads only
   the statistics above from the words; a mean, a rate, a count, an interval bound, a q, a second odds ratio
   is compared only if the claim says where it came from. Under `stated.at`, map the place in the cited record
   to the number exactly as the sentence writes it, and under `stated.compare` give the direction the
   sentence states as `[place, ">" or "<", place]`:
   `{"id": "k2", "text": "Patients sent to a skilled nursing facility were readmitted more often than those sent home (19.9% vs 11.4%)", "cites": "c018", "stated": {"at": {"snf.proportion": "19.9%", "home.proportion": "11.4%"}, "compare": [["snf.proportion", ">", "home.proportion"]]}}`
   `{"id": "k3", "text": "... odds ratio 1.92 (95% CI 1.50 to 2.46, p < 0.001)", "cites": "c024", "stated": {"at": {"terms.discharge_to[snf].or": "1.92", "terms.discharge_to[snf].ci_low": "1.50", "terms.discharge_to[snf].ci_high": "2.46", "terms.discharge_to[snf].p": "<0.001"}}}`
   A place is the path of keys inside the record's result, joined by dots; list a record's places with
   `python3 <skill-dir>/scripts/binding_audit.py ledger.json --paths c018` (or `L.paths("c018")`). A number
   taken from a second record: cite both ids (`"cites": ["c018", "c002"]`) and write `"c002:proportion"`. A
   number the record holds as a proportion may be written as a percentage. A number computed from two places (a gap, a ratio) is bound as `"snf.proportion - home.proportion": "8.5"`
   or `"snf.proportion / home.proportion": "1.75"`; put first the group the sentence says is higher ("A is 8.5
   points above B" is `A - B`, "A is 8.5 points below B" is `B - A`), whatever order the record lists them in. A sentence that states an outcome of a
   test in words and writes no number for it (significant or not, survives a correction or does not) carries
   that outcome as a comparison with the level used: `"compare": [["p", "<", 0.05]]`,
   `[["p", ">=", 0.05]]`, or for a corrected value in a second cited record `[["c021:q.c008", "<", 0.05]]`.
   Without it the script reads nothing of that sentence's outcome. A `d` or `t` written without a sign is
   compared by size, since its sign only reflects the order of the two groups; give the direction under
   `compare`. A test across three or more groups names no group: put "the groups differ" (citing that test)
   and "A is lower than B" (citing the two-group test) in separate claims, or the second fails as
   GROUP_MISMATCH. A number that is not a result (a
   definition such as "30 days", a cut-off you name with its source) goes under `"context": ["30"]`; the
   report lists these for the reader. Choose each place from what the sentence means (which group, which
   term, which level), before the first run. A wrong number, a wrong place or a wrong direction fails as
   VALUE_MISMATCH or SIGN_MISMATCH. Every number left over is flagged UNBOUND_NUMBERS with the places in the
   cited record it would fit (a rate or count too, even one the record could give somewhere): bind it only
   if that place is what the sentence means (a number can fit a place by chance), compute and cite the right record if none is, and never mark a result as context to
   clear the flag. Report the count of claims that still hold an unbound number; they are unchecked. Claims the author marked uncertain get `"supported": false`: they are counted, not audited. Then
   list every other number in the report that you did not turn into a claim (descriptive rates,
   recommendations' targets) with the reason, so the reader knows what the audit did not cover.
3. **Run the deterministic audit:**
   `python3 <skill-dir>/scripts/binding_audit.py ledger.json claims.json --strict --report <write-up>.md --out audit.md --json audit.json`
   (`--report` is the write-up the claims came from: `audit.md` then lists every number in it that no claim
   contains, and flags a claim whose text is not in the write-up word for word (CLAIM_TEXT_NOT_IN_REPORT) or
   whose cited id the write-up does not give where the sentence stands (CITATION_NOT_IN_REPORT). A citation at
   the end of a paragraph or list item covers every sentence in it: keep such a finding as one claim with
   that id, and do not split it into sentences, or the sentence that names the variables is parted from the
   numbers. Only a finding whose whole paragraph or list item carries no id gets `"cites": null`; never give
   it an id you picked. Add a claim for each finding number on that list, or say in the review why it needs none.)
   (standard library only; the column matching and p rule are the paper's own code). `--strict` adds four
   classes beyond the paper's, reported separately: SIGN_MISMATCH (wrong sign of r, "higher"/"lower" against
   the recorded group means of a two-group test, or a `stated.compare` the record contradicts), VALUE_MISMATCH
   (a number bound under `stated.at` that differs from the record at that place to the digits it is written
   with, or a place the record does not hold), STAT_MISMATCH_EXT (a p, r, t, F, chi2 or d written with "=", or an odds ratio written "OR" or "odds ratio", that the recorded value does not round to at the digits it is written with: "d = 0.33" against a recorded 0.3246 fails, so copy from the record and round once) and
   GROUP_MISMATCH (wrong or omnibus comparison). The report's last column lists flags for a hand check, among
   them UNBOUND_NUMBERS (numbers in the claim nothing compared with a record), OUTCOME_NOT_COMPARED (a q, or a p of 0.01 or more, is
   written but no `stated.compare` says whether the sentence calls it significant: add one), OUTCOME_WORDING (the comparison says significant and the sentence holds a negation, or the
   reverse: read the two against each other), SIZE_ONLY (a `d` or
   `t` without a sign was compared by size; give the direction), BOUND_NOT_IN_TEXT (a binding
   for a number the sentence does not write), DIRECTION_BOUND (the words
   could not be read, so the direction was checked as `stated.compare` gives it: confirm it says what the
   sentence says), STAT_PLACE_DIFFERS (a p, r, t, F, chi2, d or odds ratio was read at its bound place, and
   the words point at another value in the record: check the place), VARIABLES_FROM_OTHER_RECORD (a column the
   claim names is used only by a second cited record; the first cited record must use at least one column the
   claim names, or the claim fails VARIABLE_MISMATCH), DIRECTION_UNCHECKED (the record holds no group means, or the script could not tell which group the
   claim means; a per-level record of proportions, such as {"home": {"n": .., "rate": ..}, ...}, is checked
   against "more likely" / "less often" / "higher rate" wording when the claim names two of its levels, or,
   for 0/1 levels, both the grouping column and the outcome column (add aliases for both); and a model's
   stats are read per term, nested ({"age": {"or": .., "p": ..}}, or by column then level: {"discharge_to": {"snf": {..}}}) or flat ({"p_age": ..}), at the term of the
   column the claim names, and for a category at the level the claim names; when no single term fits,
   STAT_TERM_UNCLEAR says the numbers were not checked) and RATE_NOT_RECORDED / COUNT_NOT_RECORDED (a stated percentage or "x of y" count the cited record cannot give; a stated q is compared with the record's "q" values: it fails as STAT_MISMATCH_EXT when it misses the q of the one column it names (or the record's only q), is flagged Q_LEVEL_NOT_COMPARED when it is the level the record holds beside them, and Q_NOT_MATCHED when it fits none of several q values; flags, since rates are often taken from another record: cite that record or check by hand) and RECORD_WARNING (the cited record carries a warning, such as a chi-square with an expected
   count below 5). DUPLICATE_ID means the log has two computations with the cited id; fix the log before
   trusting the verdict. Limits of strict mode are in `references/blind_spots.md`. Each claim gets the first
   failing class, in this order, with any later failures listed under "also":

   | Class | Meaning |
   |---|---|
   | MISSING | cites nothing, or an id not in the log |
   | ERRORED | the cited computation failed or returned nothing |
   | VARIABLE_MISMATCH | the claim names columns the cited computation did not use |
   | STAT_UNVERIFIABLE | the claim states a test statistic; the cited computation records none |
   | STAT_MISMATCH | stated p on the other side of 0.05 or 0.01, or more than tenfold off; or a stated effect size whose magnitude differs from a cited correlation's \|r\| by more than 0.02 |
   | CLEAN | no implemented rule found a defect. A screening result, not proof the claim is right |

   MISSING and ERRORED are existence defects: a "does the source exist and did it finish?" check catches them.
   The other three are *semantic* defects. The cited computation exists and finished, so only a check against
   its content catches them.

   The variable rule runs only when the claim names at least one dataset column and the cited computation
   records at least one. Otherwise the script reports **VARIABLE_CHECK_DISENGAGED**. Treat that as "not
   checked", never as "passed".
4. **Act on every defect class.** In the paper's human validation, the majority of three blinded raters
   labeled all 40 sampled flagged claims defective.
5. **Then check every CLEAN claim by hand, and show it.** The same raters also labeled 15 to 30 of 80 sampled
   CLEAN claims defective (by rater; labels not adjudicated), mostly for reasons outside the rules. The script
   flags what it can; `references/blind_spots.md` explains each point:
   - **Comparison group**: does the cited test compare the groups the claim is about, not an omnibus test or
     another contrast? In the paper's tally of two raters' reason codes, this was the most frequent reason on
     CLEAN claims they labeled defective.
   - **Quantity not recorded**: a number in the claim the record does not hold (an effect size next to a
     t-test, a mean, a %). The second most frequent reason. It is unchecked, not necessarily wrong: compute
     and record it, or drop it.
   - **Direction**: the paper's rules compare magnitudes only, so a wrong sign passes them; strict mode checks
     r and two-group means where it can read the wording, nothing else.
   - **Test identity**: the test the claim names against the test that actually ran.
   - **Test fits the counts**: a chi-square p with an expected count below 5, or a firm conclusion ("no
     effect", "only through X") drawn from a non-significant p or a few events. This applies to every finding that rests on that test, whatever its verdict. Giving the small count is
     not enough: name the group and write what follows, in one sentence ("ward E has 25 patients, so an
     expected count is 3.3 and this chi-square p is approximate; treat the finding as unsettled").
     A converted log may keep the smallest expected count under its own key and raise no warning: open the
     cited record of every chi-square and look.
   - **p at a threshold**: rounding can flip a faithful p = 0.04996 against a recorded 0.0500.
   - **One of several tests**: when the report ran several tests and a finding rests on a p between 0.01
     and 0.05, run a correction over the report's tests (`L.bh(ids)`), cite it, and say whether the finding
     survives. "True but weak" without that computation is not a verdict.
   - **Causal wording** on associational evidence.

   A finding whose numbers, groups and direction match its record holds, even when it uses a cut-off the
   author chose without a source: mark it "holds; cut-off unsourced" and count it among the findings that
   hold. Defective means the claim and its computation disagree, or the wording says more than the
   computation shows.

   Write the result as one row per CLEAN claim, with an answer and the evidence for each point, taken from
   that claim's own record (its groups, its numbers); the same stock line on every row is not a check (for example
   "group: claim is about smokers, cited test compares three age bands: FAIL"). Announcing the check without the
   rows does not count. Report "CLEAN after hand check" as its own count.

   Carry every flag the script raised into the review, even when your own recomputation agrees with the claim.
   If the script says QUANTITY_NOT_RECORDED, write "the cited record does not hold this number; my recomputation
   (c003) gives 0.62, so it is right but untraceable as cited", not just "holds".
6. **Use an LLM or a human reader as a second opinion, not as ground truth.** In the paper, LLM judges rejected
   many claims the rules passed, but they changed verdicts when the same prompt was repeated. On a constructed
   set, the primary judge rejected 26 of 65 claims that matched their record on variables and p; all of them
   stated an effect size the record did not print. A judge's rejection is a reason to look, not a defect by
   itself. The rules give reproducible verdicts; readers cover the blind spots.

## Report the audit honestly

Fill this structure and keep it short:

```
## Claim audit
Claims: N supported, M marked unsupported or withdrawn.
Verdicts: MISSING a, ERRORED b, VARIABLE_MISMATCH c, STAT_UNVERIFIABLE d, STAT_MISMATCH e, CLEAN f
(of which g had the variable check disengaged). Strict classes, if run: ...
Numbers bound to a record place: n. Claims still holding an unbound number: u (list them: unchecked).
CLEAN after hand check: h of f.
Numbers in the report not audited: list, with the reason.

| Claim | Cites | Verdict | Why | Hand check: group / direction / quantity / test / wording |
...

Effect on conclusions: for each recommendation, whether the report's own cited support holds; then, separately,
any support you found yourself. "Supported by my recomputation" does not make the report's citation sound.
What happened to each defective claim: corrected (cites the right computation or a new one), weakened,
or withdrawn. Say which; a claim that disappeared was not corrected.
What CLEAN does not mean: not that the claim is true or causal, nor that the right test was run.
```

Before finishing, recount: every count in the summary (defective, CLEAN, surviving findings) must match the
per-claim table. Your review follows the rules it applies: association wording in your own sentences (not "X is
the strongest driver" while telling the report to drop causal words), rankings that agree with the effect sizes
you report, weak results stated weakly, and any cut-off you bring in named with its source.

Three points from the paper that keep a report honest:
- **Count what stopped being said.** In the paper's comparisons, stricter configurations produced fewer
  supported claims, and the full set of checks gave more runs with no supported claim at all. Most of this came
  from the abstention check; for the binding check alone no rise in claim-free runs was detected, though a rise
  of up to 12 percentage points was not ruled out. An analysis that claims nothing has no defects, so a lower defect
  count is not proof of better analysis. Report the outcomes separately: failed, no supported claim, claims
  with a defect, claims without one.
- **Binding is not discovery.** A claim can be perfectly bound to an irrelevant test. Where ground truth or a
  known answer exists, also measure whether the true drivers were found. The paper also showed completeness
  rubrics can be gamed: a template that found none of the true drivers scored *higher* completeness than
  agents that found some. As a practical cross-check (our suggestion; in the paper it was a descriptive
  reference on three benchmark datasets), compare with a plain pipeline: rank features by |Cohen's d|,
  Welch-test the top five, apply Benjamini–Hochberg (see `references/analysis_hygiene.md`).
- **Do not quote the paper's rates as general rates.** They belong to its models, datasets and prompts. What is
  expected to carry over: semantic binding defects exist even when every citation resolves, and enforcing the
  checks reduces them. The paper checks one cited computation per claim, on benchmark (not field) data.

## When the user is building an AI analysis agent

Give them `scripts/guard.py` with `binding_audit.py` and `paper_binding.py` (all three, one folder) and build on
it rather than re-implementing the rules. Read `references/agent_guard.md` first. Then fit it to their agent:
show how each of their tools calls `record(...)` with its column arguments, set `columns` and `group_columns`
from their CSV, and run the guard on planted claims (wrong columns, wrong p, uncited, unknown id, errored call,
one faithful claim, one claim with the wrong direction) so they see it reject and accept. For two-group tests
record the group order and means so "higher"/"lower" can be checked. Tell them plainly that the guard is three
files, not one. Their design must stand on its own: `guard.py` lists its limits in its docstring; anything
more goes into the design itself or a copy of `references/blind_spots.md` placed beside it. Do not point them
to files they will not have.
