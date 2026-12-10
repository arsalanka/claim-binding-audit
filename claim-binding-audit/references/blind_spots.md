# Blind spots of the binding rules: what a human must check

The deterministic rules catch the defect classes they define. In the paper, three blinded human raters labeled
many rule-accepted (CLEAN) claims defective; their recorded reasons lay mostly outside the rule set. Check each
CLEAN claim on these points. The script flags the ones it can detect; the rest need reading.

## 1. Comparison group (most frequent reason recorded by two of the raters; unadjudicated)
Does the cited computation compare the groups the claim talks about?
- Claim: "Systolic_bp is higher in smokers". Cited: an ANOVA across all three smoking_status levels, or a
  t-test of *any* cardiovascular diagnosis vs none. The number is real but answers a different question.
- Fix: cite (or run) the contrast the claim asserts: smokers vs non-smokers, or rewrite the claim to match the test.

## 2. Asserted quantity not recorded (second most frequent reason)
The claim states a number the cited record does not hold: an effect size beside a t-test that records only t
and p, a mean difference, a percentage, a "3x higher".
- Fix: compute it and cite that computation, or remove the number.

## 3. Direction / sign
The magnitude rule compares |r| only. "Higher discount raises basket size" with a recorded r = -0.12 passes it.
- Fix: read the sign of every correlation and every mean difference against the claim's words.

## 4. Test identity
"An ANOVA showed…" citing a chi-square passes if variables and p agree. Name the test that actually ran.

## 5. Wording that names no variable
"Sensor calibration errors contribute to defects" names no column, so the variable check never runs. In the
paper's main ablation, guarded agents wrote a somewhat larger share of such claims (other cohorts were flat or
reversed, and the paper does not claim evasion). Treat unresolved claims as unchecked, not as passed: ask
which column the claim means and check that column against the citation.

## 6. p at the threshold
A faithful claimed p = 0.04996 against a recorded p = 0.0500 is rejected by the threshold rule; a recorded
p printed as 0.0000 is below 5e-5. Look at unrounded values before calling either a defect.

## 7. Causal wording
"Drives", "causes", "root cause" over a correlation or a group difference. CLEAN binding says nothing about
causation. Downgrade to "is associated with" unless there is a design that supports causation.

## 8. Multi-step derivations
The rules check one claim against one cited computation. A number derived through several steps (filter, then
aggregate, then test) needs each step traced; cite the last step and keep the chain in the ledger.

## 9. Limits of `--strict`
Strict mode checks direction only for r and for two-group tests whose record holds the group means or the group
order with a signed t ("Cholesterol is lower in smokers (t = 4.1)" fails when the record shows smokers higher).
It does not check direction on F or chi2, nor on a rate unless the record is a per-level proportion record (below). It reads a 0/1 group from the label column's name ("in
smokers", "in non-smokers", "without HDF", "HDF = 0") and other groups from the level's name ("in the control
group", "Type L"), and the direction from a short word list (higher, lower, greater, smaller, larger, elevated,
reduced, longer, shorter and a few more). "More", "less", "above" and "below" are not read: set
`stated.direction` or check by hand. When the record holds no means, the direction is negated, both directions
appear, the group cannot be placed, or the sentence also holds a statement of how often the outcome occurs
("fewer HDF failures at higher torque", "less likely", "more common"), it reports DIRECTION_UNCHECKED and
decides nothing. A per-level proportion record (`{"home": {"n": .., "rate": ..}, "snf": {..}}`: one number
between 0 and 1 shared by every level) is the exception: there "more likely", "less often" and "the rate is
higher" are the direction and are checked. Its limits: a count ("fewer readmissions") is not checked, because a
smaller group can have fewer events and the higher rate; with more than two levels the claim must name exactly
two of them (one level against the rest, or "the highest", is reported unchecked); 0/1 or True/False levels
are read only when the claim names every label column the computation used, the grouping and the outcome,
because the record does not say which of them owns the levels (a grouping that is an expression such as
"hba1c > 8" is therefore unchecked; a column that is not a label column is read when `level_aliases` names
its values); a single per-level number between 0 and 1 that is
not a rate (a per-group p-value, a share of the sample) is read as one; and percentages (11.4) or a record
with confidence bounds beside the rate are unchecked. In every two-group check a group negated in other words
("patients lacking a follow-up", "who missed it", "when HDF is absent") is read as the group itself and can
fail a true claim, and so can "without the X" (with an article): write "without X" or "X = 0", or add the
phrase to `level_aliases` under value 0. A claim about a model that leaves a column out ("without HbA1c,
the adjusted OR for sex is 0.82") names that column, so the variable check fails a true claim with
VARIABLE_MISMATCH; list the exact phrase ("without HbA1c") under `not_columns` before the first run, and
NOT_COLUMNS_APPLIED will show the reader it was done. Two levels that read alike in prose (">50K", "<=50K") are not placed;
the direction is reported unchecked. A correlation claim that states no r and whose words say the opposite of the recorded sign
("higher X goes with higher Y" for a negative r) is flagged DIRECTION_CHECK (the guard rejects it). Strict
mode sees label columns, not label values: "setosa has the shortest petals" citing a three-species ANOVA, or
a virginica claim citing a setosa-vs-versicolor test, can pass; check these by hand. A one-way ANOVA whose
record shows exactly two groups is the same contrast as a t-test and is not flagged; one with more than two
groups, or whose number of groups is not recorded, fails a comparative claim. In both modes, a stated
"p = 0.0000" is read as p < 0.001, and a claim that names only label columns (a Fisher test of HDF by Type) is
checked against the label columns the computation used.

## 10. Tests that do not fit the counts, and weak results stated firmly
A chi-square p on a table with an expected count below 5 (rare events split by a cut-off) can be much too
small; Fisher's exact test is the check on a 2x2 table. `ledger.py` records `min_expected` and a warning, and
the audit repeats it as RECORD_WARNING. A non-significant p is stated as "no association detected", and "only
through", "explained by", "independent of" need a model that tests them.

## 11. Everyday words: aliases are the agent's judgment
`aliases` (phrases for a column) and `level_aliases` (phrases for a value of a category column) are written
by the agent, so a wrong mapping makes a claim look bound to something it is not about. The script refuses
only structural faults (one phrase for two columns or two values, empty phrases, a phrase that is another
column's name); whether "skilled nursing facility" really means `snf` is checked by a person reading the alias
table in `audit.md`. A column whose name is a single everyday word also matches that word in passing: "at
discharge" binds `discharge_to` and can raise COMPARISON_GROUP_DIFFERS, GROUP_MISMATCH or VARIABLE_MISMATCH on a sentence
that is not about discharge destination. A value alias names its column in the same way ("sent home" is read
as `discharge_to`), so a short everyday phrase given as a value alias can fail a sentence that uses it in
passing; a value alias inside a column's alias or a `not_columns` phrase is not read. List such phrases under `not_columns` before the first run; a phrase
added there later shows in the alias-change list of `audit.md`. Level aliases feed the direction check, the choice of a
model's term and, through the column they name, the variable rule. `--report` counts a number as covered if any
claim contains it, so a number repeated in a different finding is not listed; a number written without its
leading zero (".21") is not compared.

## 12. Numbers the rules do not compare
**Bindings first.** In strict mode a claim can bind each number to its place in the cited record
(`stated.at`, `stated.compare`; see SKILL.md, Mode B step 2). A bound number is compared exactly, to the
digits it is written with, at the place named, so most limits in this section apply only to numbers left
unbound, which the audit lists as UNBOUND_NUMBERS. What bindings do not remove:
- The bindings are written by whoever wrote the claims. The script checks that the record holds that number
  at that place; it cannot check that the place is what the sentence means. A binding of "19.9%" to the home
  group's rate, in a sentence about nursing facilities, passes if the home rate is 19.9%. The audit prints
  claim and binding side by side: read them.
- `stated.compare` checks the direction the field states. When the words can be read, they are still checked
  (a contradiction fails); when they cannot, the flag DIRECTION_BOUND says the words were not read.
- A number declared under `stated.context` is not compared with anything. The report lists them.
- A gap can be bound either way round ("a - b" or "b - a"); only `stated.compare` or the words fix its
  direction. With several cited ids, only the first is looked for in the write-up.
- A gap or a ratio binds as "<place> - <place>" or "<place> / <place>", each side one place; anything further
  derived (a sum, "a - b - c", a percentage change) is refused as VALUE_MISMATCH and needs its own record.
- A statistic the words give with "=" must round from the record at its written digits; one written with
  "≈", "~" or a bound ("p < 0.05"), one given only as a `stated` field, or one compared against a recorded 0
  (a printed "0.0000"), gets the looser rules only.
- With `--report`, a claim's text is searched in the write-up ignoring spacing, case, emphasis marks and the
  punctuation the claim ends with, and
  its cited id is searched in the paragraph or list item the text stands in. A sentence that was reworded for
  the claims file, or whose id stands in another paragraph (a table, a footnote), is flagged; check those by
  hand.
- A number is found in the text by its digits. Numbers written as words ("twice", "a third", "eight of ten")
  are not found and not listed.
- A statistic the words give (p, r, t, F, chi2, d, odds ratio) is read at its bound place only when that
  place's last key is the same statistic; otherwise the text rules below choose the place. When the bound
  place holds another value than the one the text rules would read, the bound one is used and the flag
  STAT_PLACE_DIFFERS says so: a binding to the wrong term passes with that flag only.
- A number bound in a second cited record adds that record's columns to the variable check. The first cited
  record, whose statistics the rules read, must still use a column the claim names (else VARIABLE_MISMATCH);
  columns found only in the other record are flagged VARIABLES_FROM_OTHER_RECORD, not failed.
- A sign is part of the number ("0.31 lower" bound to a recorded -0.31 fails: bind the place that holds what
  the sentence states). A percentage is read against a value between -1 and 1 as a proportion only, so a
  record that keeps a percentage below 1 ("0.4" for 0.4%) does not fit "0.4%". A number written without "%"
  also fits a recorded proportion times 100 ("19.9" for 0.199).
- The same number written twice in a claim is covered by one binding of that value.

The rest of this section describes how numbers are treated when they are not bound.

The rules compare p, r (and in strict mode t, F, chi2, d and an odds ratio recorded as "or" or
"odds_ratio") with the record. In strict mode a stated percentage the record cannot give (as a proportion,
a percentage or a ratio of two counts it holds) is flagged RATE_NOT_RECORDED, and an "x of y" count whose
numbers it does not hold COUNT_NOT_RECORDED; these are flags, not failures, because a write-up often takes a
rate from another record, so a wrong rate is CLEAN with a flag. Any ratio of two recorded counts counts as a
match, so a wrong rate that happens to equal another ratio in the record passes. Confidence bounds and means
are not compared. Only the first odds ratio in a claim is compared.
A model's term is chosen by the column a claim names; when that column has one term (sex: "male"), a claim
about the other level ("OR for female sex 0.79") is read at that term, so check the level by hand. A claim
whose term cannot be singled out gets STAT_TERM_UNCLEAR and its numbers are not checked. The term is found by
the column and level words as the record writes them ("discharge_to", "snf"); a claim that names them only in
everyday words ("skilled nursing facility") may get no term and its odds ratio goes unchecked, without a
flag, unless a value alias (`level_aliases`) names the level. A value alias for a level the model records no
term for (the reference level: "women" when the term is `C(sex)[T.M]`, "no follow-up" for a 0/1 column) gets
STAT_TERM_UNCLEAR, right or wrong: the record holds no odds ratio for that level. A 2x2 count table
({"table": ..} with `col_a`/`col_b` args, as `ledger.py` records Fisher's exact test; its chi-square record
holds no table) feeds the direction check. When both columns are 0/1 the claim must name the level of both,
by column name, alias or value ("followup_7d = 0", "without follow-up", "non-readmitted"): a column named
alone may be the outcome, so the direction is then reported unchecked, as it is when the table reads both
ways for a claim or the claim names the reference group after "than" with its label in brackets. A warning
stored in a converted log under another name than `warning` (for example a minimum expected count) is not
repeated as RECORD_WARNING; read the record.

A stated Benjamini-Hochberg q ("q = 0.056") is compared in strict mode with the q values the cited record
holds under "q" (read at the one column the claim names when they are keyed by column); a q the record does
not hold is not checked, nor is one whose recorded values the script cannot all read (a nested entry, a text
such as "<0.001"). A stated q that fits no recorded value and equals a number the record holds beside its q
values (the level of the correction: `ledger.py` records `alpha`) is read as that level ("eight of ten remain
below q = 0.05", "not significant at q < 0.05") and flagged Q_LEVEL_NOT_COMPARED, right or wrong; when the
record holds no level, it is flagged Q_NOT_MATCHED. A stated q fails only when it misses the q of the one
column the claim names or the record's only q; against several q values it is flagged Q_NOT_MATCHED.
`ledger.py` keys the q values by computation id: the q is read at the one member computation whose own
columns (group columns aside) the claim names, and a miss there fails; when no single member fits, any
member's q that fits passes the claim and one that fits none is flagged, not failed. Bind the q
(`"q.c009": "0.004"`) to remove the guess.
Counts written without "of" or "out of" ("392 readmissions") are not compared.

**A superlative next to an omnibus test.** "Highest", "lowest", "largest" or "smallest" in a claim that cites an
omnibus test gives GROUP_MISMATCH, because such a test names no group. The one exception: the superlative
describes a number that `stated.at` binds to a top-level place of the record ("smallest expected count 3.3" bound
to `min_expected`). Without that binding the sentence fails even when it is true; bind the number or reword it.
The rule does not see a group named between the superlative and that number ("highest in snf with min_expected
3.3" passes): keep the sentence about the count apart from any sentence about a group.
`L.counts(col, by=...)` leaves out rows whose `by` value is missing.
A `d` or `t` bound under `stated.at` and written without a sign is compared by size only; the direction is
checked only if the claim gives it under `compare` or in words the script reads.

**Outcome words.** The script does not read whether a sentence calls a result significant. Two aids, both
flags for a person and never verdicts: OUTCOME_NOT_COMPARED (a q, or a p of 0.01 or more, is written and no
`stated.compare` states the outcome) and OUTCOME_WORDING (the comparison, or failing one the cited record's own
p when it is below 0.01 or at least 0.05, reads one way and the sentence's negation the other). The second
rests on a plain negation pattern: a sentence with a negation about something else ("no single column
dominates") is flagged needlessly, a caveat with a negation can hide a wrong outcome word, and a claim whose
cited record holds no p (a rate, a model term) is not seen at all.
