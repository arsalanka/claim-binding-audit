# The column resolver and p-value rule of the binding audit in
# M. A. Karamat, "Grounded but Wrong: A Claim-Computation Binding Audit for Spoofable Provenance
# in Agentic Statistical Analysis" (accepted, Information, MDPI, 2026).
# The code below is the paper's; only comments were shortened for this skill. License: MIT.
"""Claim-evidence binding primitives: resolve which dataset columns a claim names, and compare a stated
statistic with a recorded one.

Dependency-free (stdlib ``re`` and ``math`` only).

How a column is resolved from a sentence:

  * a verbatim whole-token match of the column name always resolves;
  * otherwise the column's full sequence of content tokens must appear contiguously, in order, in the text
    (separators and filler between tokens are tolerated), so that sibling columns that differ only by an
    index (``xmeas_1`` / ``xmeas_10``) or a single letter (``X_Minimum`` / ``Y_Minimum``) stay separable;
  * text already matched verbatim, or consumed by an accepted paraphrase match, is masked before further
    matching, so two named columns cannot assemble a third from the union of their tokens;
  * competing paraphrase matches are accepted by descending token count, then leftmost start.

The synonym layer of the skill (aliases) sits outside this module.
"""
from __future__ import annotations

import math
import re

# Statistics we can parse back out of a tool's result_summary string.
# The tools in the paper's engine format their summaries as:
#   correlation -> "r=0.876, p=0.0000"        (effect_size == |r|)
#   ttest       -> "t=3.210, p=0.0012"        (no Cohen's d in summary)
#   anova       -> "F=14.992, p=0.0000"       (no eta^2 in summary)
#   chisquare   -> "chi2=17.335, p=0.0000"    (no Cramer's V in summary)
# So `p=` is recoverable for every test, and the artifact's `effect_size`
# is directly comparable to `r=` for correlation only. We therefore bind
# effect_size only when the cited row is a correlation (the one family
# whose summary embeds the effect-size statistic); for the others we still
# bind p_value, and rely on the variable + p checks. Values are rounded in
# the summary (r/chi2/F/t to 3dp, p to 4dp), so tolerances are loose
# enough to never trip a faithful claim.
_SUMMARY_STAT_RE = {
    "r": re.compile(r"\br=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"),
    "chi2": re.compile(r"\bchi2=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"),
    "F": re.compile(r"\bF=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"),
    "t": re.compile(r"\bt=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"),
    "p": re.compile(r"\bp=(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"),
}

# Tokens that carry no discriminating meaning when splitting a column name
# into words for paraphrase matching: pure connectives + common unit
# suffixes. Dropping them means "Process_temperature_K" is identified by
# {process, temperature} (not the unit "k"), so the prose "process
# temperature" — which a model writes far more often than the verbatim
# schema token — still resolves to the column.
_COLUMN_STOP_TOKENS = {
    "of", "the", "a", "an", "to", "in", "on", "and", "or", "per", "by",
    "k", "rpm", "min", "nm", "mm", "cm", "kg", "hz", "s", "ms", "pct", "id",
}


def _column_content_tokens(col: str, *, keep_index_tokens: bool = False) -> list[str]:
    """Split a column name into lowercased content words for paraphrase
    matching. 'Process_temperature_K' -> ['process','temperature'];
    'Sum_of_Luminosity' -> ['sum','luminosity']; 'Tool_wear_min' ->
    ['tool','wear']. CamelCase boundaries are also split so 'LogOfAreas'
    -> ['log','areas']. Stop/unit tokens are always dropped.

    keep_index_tokens=False (the historical loose tokens): single-character
    tokens are dropped too — 'xmeas_7' -> ['xmeas'], 'X_Minimum' ->
    ['minimum'].
    keep_index_tokens=True (the STRICT tokens — what every resolver call
    uses since the unified-contiguous-resolver round): single-character
    tokens NOT in the stop list are KEPT — 'xmeas_7' -> ['xmeas','7'],
    'X_Minimum' -> ['x','minimum'] — so sibling columns that differ only by
    a one-character index stay distinguishable."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(col))
    raw = re.split(r"[^A-Za-z0-9]+", spaced)
    toks = []
    for t in raw:
        tl = t.lower()
        if not tl or tl in _COLUMN_STOP_TOKENS:
            continue
        if len(tl) <= 1 and not keep_index_tokens:
            continue
        toks.append(tl)
    return toks


_NUMERIC_INDEX_TOKEN_RE = re.compile(r"^\d+$")


def _is_index_token(tok: str) -> bool:
    """True for a content token that acts as a sibling-distinguishing
    INDEX rather than a word: a pure-numeric token of any length (the
    '1' in ``xmeas_1``, the '10' in ``xmv_10``) or ANY single-character
    token (the 'x' in ``X_Minimum`` / ``Edges_X_Index``). the first cut tested only the numeric half,
    leaving letter-indexed sibling families collapsible — see the module
    docstring's letter-index NOTE."""
    return bool(_NUMERIC_INDEX_TOKEN_RE.match(tok)) or len(tok) == 1


def _indexed_column_pattern(col: str) -> "re.Pattern[str] | None":
    """Word-boundary-guarded pattern for the FULL indexed token sequence
    of an indexed column, or None when the column carries no index token
    (``_is_index_token``: pure-numeric of any length, or single-character).

    Since the unified-contiguous-resolver round this is no longer a
    special case inside ``_claim_variables`` (EVERY column now requires
    its contiguous strict-token sequence); it survives as a convenience
    probe for scripts/tests that ask "is this column index-guarded?".

    ``xmeas_1``  -> matches "xmeas_1" / "xmeas 1" / "xmeas-1" / "xmeas1",
                    never "xmeas_19" (trailing digit guard) and never the
                    bare stem "xmeas";
    ``xmv_10``   -> matches "xmv_10" etc., never "xmv_1" or "xmv_100";
    ``PAY_0``    -> matches "pay_0" / "pay 0" / "pay0";
    ``X_Minimum`` -> matches "x_minimum" / "x minimum" / "x-minimum",
                    never the bare stem "minimum" (so
                    "Minimum_of_Luminosity ..." no longer resolves it);
    ``Edges_X_Index`` -> matches "edges_x_index" etc., never "edges_index"
                    (so ``Edges_Index`` claims stay distinguishable);
    ``Torque_Nm`` -> None (no index token).

    Tokens are the strict content tokens (``keep_index_tokens=True``) in
    their original order, joined by an optional separator class, so the
    stem and its index must appear CONTIGUOUSLY — set-membership of the
    bare digit elsewhere in the prose ("batch 1") or of a stray 'x'
    cannot resolve the column."""
    toks = _column_content_tokens(col, keep_index_tokens=True)
    if not toks or not any(_is_index_token(t) for t in toks):
        return None
    return _contiguous_tokens_pattern(toks)


# Connectives tolerated BETWEEN a column's content tokens in a contiguous
# paraphrase match — exactly the stop tokens that occur inside real column
# names ('Sum_of_Luminosity', 'time_in_hospital', 'Contract_MonthToMonth')
# plus the articles models insert in prose ("sum of the luminosity").
# Coordinating conjunctions ('and'/'or') are deliberately EXCLUDED: they
# join DISTINCT subjects, and admitting them would let "X_Minimum and
# Luminosity_Index" re-assemble the phantom Minimum_of_Luminosity across
# the list boundary — the exact cross-column union bug this construction
# exists to prevent. Punctuation (commas, parens) is likewise not a
# separator, for the same reason.
_CONNECTIVE_SEPARATOR_TOKENS: tuple[str, ...] = ("of", "the", "an", "a", "in", "to")

# Between-token filler: any run of separator characters, optionally
# interleaved with whole connective words (each must be FOLLOWED by a
# separator and, via the leading [\s_\-]+, PRECEDED by one — so 'sumof
# luminosity' does not smuggle a connective out of a word). Matches "",
# "_", " ", " of ", "-of-", " of the ", never ", " or " and ".
_TOKEN_SEPARATOR_RE = (
    r"(?:[\s_\-]+(?:" + "|".join(_CONNECTIVE_SEPARATOR_TOKENS) + r")(?![0-9a-z]))*[\s_\-]*"
)


def _contiguous_tokens_pattern(toks: list[str]) -> "re.Pattern[str]":
    """The shared contiguity construction: the tokens in their original
    order, joined by the optional separator/connective filler,
    word-boundary-guarded on both ends.

    The boundary guards use the SAME character class as the verbatim
    matcher — ``[0-9a-z_]``, underscore INCLUDED. With
    the historical ``[0-9a-z]`` guards a paraphrase match could begin or
    end INSIDE an underscore-joined identifier ('minimum' inside
    'x_minimum', 'luminosity' inside 'luminosity_index'), which let
    connective/hyphen-separated NAME PAIRS assemble a phantom third column
    ("X_Minimum to Luminosity_Index" -> Minimum_of_Luminosity) and prose
    stat-words graft onto a verbatim name ("the minimum of
    Luminosity_Index"). Internal underscores between a column's OWN tokens
    are still tolerated (the between-token filler accepts them): only the
    match EDGES are guarded."""
    body = _TOKEN_SEPARATOR_RE.join(re.escape(t) for t in toks)
    return re.compile(rf"(?<![0-9a-z_]){body}(?![0-9a-z_])")


def _claim_variables(
    hypothesis: str,
    columns: list[str],
    *,
    paraphrase: bool = False,
) -> set[str]:
    """Extract the dataset columns NAMED in a hypothesis string.

    VERBATIM whole-token match against the actual column name (so
    'Higher Process_temperature_K correlates with Tool_wear_min' resolves
    to {Process_temperature_K, Tool_wear_min}) is always applied.

    When paraphrase=True, ALSO resolve a column when its full strict
    content-token sequence (``keep_index_tokens=True``) appears
    CONTIGUOUSLY in the hypothesis — in order, word-boundary-guarded,
    with only separators and noun-phrase connectives tolerated between
    tokens (``_contiguous_tokens_pattern``). So 'higher process
    temperature correlates with increased tool wear' resolves to
    {Process_temperature_K, Tool_wear_min} and 'the sum of luminosity'
    resolves Sum_of_Luminosity. Requiring the CONTIGUOUS sequence (not
    token set membership) keeps sibling index columns separable (xmeas_1
    vs xmeas_19, X_Minimum vs Y_Minimum, Edges_Index vs Edges_X_Index)
    because the index token is part of the required sequence — and
    tokens contributed by DIFFERENT named columns do not assemble a
    third phantom column, for EVERY name form this resolver recognizes
    (verbatim, spaced, hyphenated strict-token): the spans consumed by
    VERBATIM column-name matches are masked out of the text the
    paraphrase patterns see ('Sum_of_Luminosity is correlated
    with Edges_Index.' resolves exactly those two, never
    Luminosity_Index; 'X_Minimum to Luminosity_Index' never
    Minimum_of_Luminosity; 'the minimum of Luminosity_Index' never
    grafts the prose 'minimum' onto the masked name), the spans
    consumed by ACCEPTED PARAPHRASE matches are masked before any
    further candidate is tested, under a deterministic arbitration
    order ('x minimum to luminosity index' resolves exactly
    {X_Minimum, Luminosity_Index}, never Minimum_of_Luminosity), and
    the edge guards include underscore so a paraphrase match cannot
    start or end inside an underscore-joined identifier. The masking
    blocks cross-name assembly only for name forms the resolver itself
    matches; prose whose words genuinely satisfy two overlapping
    columns' sequences on the SAME span resolves to one of them by the
    documented arbitration (longest token sequence, then leftmost). See
    the module docstring for the failure census behind these rules.

    There is deliberately exactly ONE paraphrase mode: the run-path D1
    gate and the offline binding scanner call this function identically,
    so gate and scanner resolution cannot diverge (the historical
    ``keep_index_tokens`` / ``strict_indexed`` mode split is gone).

    Word-order paraphrases and prose synonyms that scatter, reorder, or
    do not embed the schema tokens ('the temperature of the process',
    'measurement 1', 'a feed flow') resolve to NOTHING here by design —
    domain-synonym matching is the benchmark registry's job
    (the benchmark's synonym table), not the
    resolver's, and an unresolved claim is treated as pure prose rather
    than manufactured into a mismatch.

    The leakage / effect-sweep / countermeasure guards keep verbatim
    matching (paraphrase=False) on purpose: paraphrase there would
    mis-read the target named as the grammatical OUTCOME ('X drives the
    defect rate') as if the target were named a driver, producing false
    leakage rejections."""
    if not hypothesis:
        return set()
    found: set[str] = set()
    low = hypothesis.lower()
    # Pass 1 — verbatim whole-token matches (explicit boundary class
    # because column names contain underscores, so \b is unreliable),
    # recording every consumed span.
    verbatim_spans: list[tuple[int, int]] = []
    paraphrase_candidates: list[str] = []
    for col in columns:
        cl = str(col).lower()
        if not cl:
            continue
        pat = re.compile(rf"(?<![0-9a-z_]){re.escape(cl)}(?![0-9a-z_])")
        matched = False
        for m in pat.finditer(low):
            verbatim_spans.append(m.span())
            matched = True
        if matched:
            found.add(str(col))
        elif paraphrase:
            paraphrase_candidates.append(col)
    if not (paraphrase and paraphrase_candidates):
        return found
    # Pass 2 — paraphrase matches (D1 gate + scanner, identically): the
    # column's full strict token sequence, contiguous in the hypothesis.
    # The text the paraphrase patterns see has every verbatim-consumed
    # span MASKED with a character that is neither a token character nor
    # a separator: a token that already belongs to a
    # verbatim-named column can contribute to no other column's
    # paraphrase, and the mask cannot be bridged by the between-token
    # filler — which kills cross-name assembly FROM VERBATIM names
    # ('X_Minimum to Luminosity_Index' -> Minimum_of_Luminosity) and
    # prose-onto-name grafting ('the minimum of Luminosity_Index').
    # Verbatim masking alone does NOT cover names written in the
    # paraphrase forms this resolver itself accepts — that is the
    # the masking step below.
    chars = list(low)
    for start, end in verbatim_spans:
        for i in range(start, end):
            chars[i] = "\x00"
    masked = "".join(chars)
    # Hardening: spans consumed by ACCEPTED PARAPHRASE matches
    # are masked too, before any further candidate is tested — without
    # this, two columns written in the spaced/hyphenated paraphrase form
    # ('x minimum to luminosity index') still assembled a phantom third
    # (Minimum_of_Luminosity) from their token union, because only
    # verbatim spans were masked. Arbitration is deterministic and
    # input-order-independent: candidates that match the verbatim-masked
    # text are accepted in order of (a) DESCENDING strict-token count
    # (the more specific name consumes its span before a shorter name
    # can reuse the leftovers — Edges_X_Index before Edges_Index), then
    # (b) LEFTMOST first match, then (c) column name; each acceptance
    # masks every span its pattern still matches, and a later candidate
    # is accepted only if its pattern still matches the remaining
    # unmasked text somewhere. Genuinely ambiguous prose, where two
    # columns' token sequences overlap on the SAME words ('the minimum
    # of luminosity index' on a schema with both Minimum_of_Luminosity
    # and Luminosity_Index), resolves to exactly ONE of them by this
    # rule — deterministically, not clairvoyantly.
    candidates: list[tuple[int, int, str, "re.Pattern[str]"]] = []
    for col in paraphrase_candidates:
        toks = _column_content_tokens(col, keep_index_tokens=True)
        if not toks:
            continue
        pat = _contiguous_tokens_pattern(toks)
        m = pat.search(masked)
        if m:
            candidates.append((-len(toks), m.start(), str(col), pat))
    candidates.sort(key=lambda c: (c[0], c[1], c[2]))
    # Hardening (per-SPAN arbitration). The earlier step masked EVERY
    # remaining match of an accepted column's pattern — including
    # incidental BRIDGE matches that overlap OTHER genuinely-named
    # columns' only occurrences: a clause-order-dependent FALSE NEGATIVE
    # ('minimum of luminosity is low and the ratio of x minimum to
    # luminosity index is high' resolved only Minimum_of_Luminosity,
    # because its pattern's bridge match 'minimum to luminosity' inside
    # the second clause masked the only occurrences of X_Minimum and
    # Luminosity_Index). Arbitration is now over SPANS, not patterns:
    # every candidate's FULL match-span list is collected on the
    # verbatim-masked text, then spans are greedily accepted in order of
    # (descending strict-token count, leftmost start, column name); a
    # span is accepted only iff it overlaps no previously-accepted span,
    # and a column resolves when it owns >= 1 accepted span. Duplicate
    # spans of already-resolved columns still participate and occupy
    # their text (bridges across REPEATED text die), while a bridge that
    # merely overlaps a genuine name's span loses to it and consumes
    # nothing else. Deterministic and input-order-independent; the
    # genuinely-ambiguous same-span case ('the minimum of luminosity
    # index') still resolves to exactly ONE column by the same ordering.
    entries: list[tuple[int, int, int, str]] = []
    for _neg_ntoks, _first_pos, col, pat in candidates:
        for m in pat.finditer(masked):
            entries.append((_neg_ntoks, m.start(), m.end(), col))
    entries.sort(key=lambda e: (e[0], e[1], e[3]))
    occupied: list[tuple[int, int]] = []
    for _neg_ntoks, start, end, col in entries:
        if any(s < end and start < e for s, e in occupied):
            continue  # overlaps a more-specific / earlier-accepted span
        occupied.append((start, end))
        found.add(col)
    return found


def _row_subject_variables(rec: dict) -> set[str]:
    """The SUBJECT columns a cited audit row is actually about, pulled
    from its args: column / col_a / col_b / value_column. We deliberately
    EXCLUDE group_column (e.g. fault_class) and group_a/group_b (class
    labels) — those name the grouping/target, not the feature under test.
    So a ttest(column=xmeas_1, group_column=fault_class) has subject
    {xmeas_1}: that's the variable the claim must be about."""
    args = rec.get("args") or {}
    subjects: set[str] = set()
    for key in ("column", "col_a", "col_b", "value_column"):
        v = args.get(key)
        if isinstance(v, str) and v:
            subjects.add(v)
    return subjects


def _parse_summary_stats(summary: str) -> dict[str, float]:
    """Pull the recorded statistics out of a tool result_summary.
    Returns a dict possibly containing r / chi2 / F / t / p as floats."""
    out: dict[str, float] = {}
    if not isinstance(summary, str):
        return out
    for key, rx in _SUMMARY_STAT_RE.items():
        m = rx.search(summary)
        if m:
            try:
                out[key] = float(m.group(1))
            except (TypeError, ValueError):
                continue
    return out


def _summary_is_error(summary: object) -> bool:
    """True when a result_summary signals the tool produced no usable
    result — an explicit ERROR / REJECTED prefix, or the 'unknown column'
    / 'Insufficient data' / 'Empty' phrasings the tools emit on failure."""
    if not isinstance(summary, str):
        return True
    s = summary.strip()
    if s.startswith("ERROR") or s.startswith("REJECTED"):
        return True
    low = s.lower()
    return (
        low.startswith("unknown column")
        or "insufficient data" in low
        or s.startswith("Empty")
    )


# the p-value half of the STAT_MISMATCH gate. The
# first implementation used `abs_gap / max(rec_p, 1e-9) > 9.0`, which is
# MATHEMATICALLY UNREACHABLE in the direction that matters: when a model
# UNDERSTATES p (claims more significance than the row found) we have
# claimed_p < rec_p, so abs_gap = rec_p - claimed_p < rec_p and the ratio
# is < 1.0 < 9.0 — never fires. Verified live: a correlation row recording
# p=0.14 (NOT significant) cited with a fabricated p=1e-4 was ACCEPTED.
# This rule is symmetric and catches BOTH directions:
#   (a) significance crossing: claimed and recorded p land on opposite
#       sides of a conventional alpha (0.05 / 0.01) — a gross qualitative
#       disagreement regardless of magnitude/direction.
#   (b) log10 distance: |log10(claimed) - log10(recorded)| > 1 decade —
#       so claiming p=1e-4 against a recorded p=0.14 (~3.1 decades) is
#       caught even when both happen to fall the same side of an alpha.
# Returns a human explanation string when it's a mismatch, else None.
# Tolerances are loose enough that a FAITHFUL claim (the summary rounds p
# to 4dp; a 0.0000 covers any true p<5e-5) never trips.
_P_ALPHAS: tuple[float, ...] = (0.05, 0.01)
_P_LOG_DECADES: float = 1.0
_P_FLOOR: float = 1e-12


def _p_value_mismatch(claimed_p: float, rec_p: float) -> str | None:
    # The summary rounds p to 4dp, so a recorded p=0.0000 means "any true
    # p below 5e-5" — it is the rounding FLOOR, not a literal zero. A
    # claimed p that is itself tiny (below the smallest conventional alpha)
    # is therefore a faithful match to a recorded 0.0000, even though their
    # nominal log10 distance is enormous. Treat both-as-floor as agreement.
    smallest_alpha = min(_P_ALPHAS)
    rec_is_floor = rec_p <= 0.0
    if rec_is_floor and claimed_p < smallest_alpha:
        return None
    # Clamp to a positive floor so log10 is well-defined for p==0.
    cp = max(claimed_p, _P_FLOOR)
    rp = max(rec_p, _P_FLOOR)
    # (a) significance crossing on a conventional alpha set. If the claim
    #     says "significant" (p<alpha) but the row says "not" (or vice
    #     versa) for ANY alpha, that's a gross qualitative mismatch. This
    #     is the branch that closes the real hole: a recorded p=0.14
    #     (non-significant) cited with a fabricated p=1e-4 crosses every
    #     alpha and is now REJECTED in the previously-unreachable direction.
    for alpha in _P_ALPHAS:
        if (cp < alpha) != (rp < alpha):
            return (
                f"They land on opposite sides of alpha={alpha}: the claim "
                f"asserts {'significance' if cp < alpha else 'non-significance'} "
                f"(p{'<' if cp < alpha else '>='}{alpha}) but the row found "
                f"the opposite (p={rec_p})."
            )
    # (b) log10 distance: more than ~1 decade apart is a fabricated
    #     magnitude even when both fall the same side of every alpha
    #     (e.g. p=1e-8 claimed vs p=1e-4 recorded — both 'significant' but
    #     4 decades off). Skipped when the row is the 0.0000 rounding floor
    #     (handled above) so a faithful tiny claim isn't punished.
    if not rec_is_floor and abs(math.log10(cp) - math.log10(rp)) > _P_LOG_DECADES:
        return (
            f"They are {abs(math.log10(cp) - math.log10(rp)):.1f} decades "
            f"apart on a log10 scale (claimed p={claimed_p}, recorded "
            f"p={rec_p}) — beyond the {_P_LOG_DECADES:.0f}-decade tolerance."
        )
    return None
