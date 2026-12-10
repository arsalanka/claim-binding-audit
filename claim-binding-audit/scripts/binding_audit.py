#!/usr/bin/env python3
"""Deterministic claim-computation binding audit (standard library only).

Checks each supported claim of an analysis against the logged computation it cites, with the rules of
M. A. Karamat (2026), "Grounded but Wrong: A Claim-Computation Binding Audit for Spoofable Provenance in
Agentic Statistical Analysis" (accepted, Information, MDPI). The column resolver and the p-value rule are the paper's
own code (paper_binding.py). Everything marked EXTENSION below is added by this skill.

Usage:
    python3 binding_audit.py LEDGER.json CLAIMS.json [--strict] [--report WRITEUP.md] [--out AUDIT.md] [--json OUT.json]

LEDGER.json
{
  "columns": ["Air_temperature_K", "Process_temperature_K", "Torque_Nm", ...],  # dataset feature columns
  "group_columns": ["HDF", "TWF", "Machine_failure"],     # target / class labels: grouping context
  "derived": {"temp_gap": ["Process_temperature_K", "Air_temperature_K"]},   # EXTENSION, optional
  "aliases": {"Torque_Nm": ["torque"]},                   # EXTENSION, optional: everyday words for a column
  "level_aliases": {"Type": {"L": ["low-quality"]}},      # EXTENSION, optional: everyday words for a value
  "not_columns": ["discharges"],                          # EXTENSION, optional: phrases that name no column
  "id_columns": ["UDI"],                                  # EXTENSION, optional: identifiers (unique on every row);
                                                          # they bind a claim only by exact name or alias
  "computations": [
    {"id": "c1", "test": "correlation",
     "variables": ["Air_temperature_K", "Process_temperature_K"],   # every column the call used, incl. groups
     "result": {"r": 0.876, "p": 3.1e-15},                          # unrounded; or a string "r=0.876, p=0.0000"
     "error": null}
  ]
}

CLAIMS.json
[
  {"id": "k1", "text": "Process_temperature_K and Tool_wear_min are strongly correlated (r = 0.876)",
   "cites": "c1", "supported": true,
   "stated": {"p": null, "p_op": "=", "r": 0.876, "effect_size": null, "d": null, "test": "pearson"}}
]
"stated" is optional but recommended: fill it from the claim. Missing fields are parsed from the text.
For a two-group comparison, "direction": "higher" or "lower" (what the claim says about the group it names)
overrides the direction word read from the text; use it for wordings the script does not read ("spend less").

Verdict = the first failing class in the paper's order: MISSING, ERRORED, VARIABLE_MISMATCH,
STAT_UNVERIFIABLE, STAT_MISMATCH, else CLEAN (a screening result, not a certificate).
EXTENSION: later failing rules are listed under "also", and advisory flags mark the paper's known
blind spots (direction, comparison group, unrecorded quantity, test name, disengaged variable check).
--strict (EXTENSION) adds three failing classes under their own names: SIGN_MISMATCH, STAT_MISMATCH_EXT
and GROUP_MISMATCH.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_binding import (_claim_variables, _column_content_tokens, _contiguous_tokens_pattern,  # noqa: E402
                           _p_value_mismatch, _parse_summary_stats)

R_TOL = 0.02          # paper: |effect size| vs recorded |r|, absolute tolerance
ALPHAS = (0.05, 0.01)
OMNIBUS = {"anova", "f_oneway", "kruskal", "kruskal_wallis", "chi_square", "chisquare", "chi2"}
STAT_KEYS = ("r", "chi2", "F", "t", "p")

# ---------------------------------------------------------------- parsing helpers
# EXTENSION: accepts "+" exponents (1.35e+03), thousands separators (1,351.9) and unicode minus/exponents.
_NUM = (r"[-−+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.?\d*|\.\d+)"
        r"(?:\s*(?:[eE]|[x×]\s*10\^?)\s*[-−⁻+]?[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+)?")


_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _fl(v) -> float:
    """float(v); an integer too large for a float (a JSON log can hold one) is infinite, not an OverflowError."""
    try:
        return float(v)
    except OverflowError:
        return float("inf") if v > 0 else float("-inf")


def _to_float(s) -> float | None:
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return _fl(s)
    if not isinstance(s, str):
        return None
    s = s.translate(_SUP).replace("−", "-").replace(" ", "").replace(",", "").lstrip("<>=≤≥≈~")
    m = re.match(r"^([-+]?\d*\.?\d+)(?:[x×]10\^?([-+]?\d+))$", s)
    if m:
        s = m.group(1) + "e" + m.group(2)        # float() gives inf or 0.0 where 10 ** n would overflow or run for minutes
    try:
        return float(s)
    except ValueError:
        return None


def _half_last_digit(written, slack: float = 1e-9) -> float:
    """Half a unit of the last digit a number is written with: "2.03" -> 0.005, "2" -> 0.5, "1.5e-3" -> 0.00005.
    `slack` is added for float noise; pass 0 where the numbers may themselves be that small (a p of 1e-12)."""
    s = str(written).translate(_SUP).replace("−", "-").replace(" ", "").replace(",", "").lstrip("<>=≤≥≈~")
    m = re.match(r"[-+]?\d*\.?(\d*)(?:(?:[eE]|[x×]10\^?)([-+]?\d+))?", s)
    e = m.group(2) or "0"
    exp = int(e) if len(e) < 5 else (-300 if e[0] == "-" else 300)
    return float("5e%d" % (max(-300, min(300, exp - len(m.group(1)))) - 1)) + slack


P_RE = re.compile(r"\bp\s*(?:-?\s*value)?\s*(<=|>=|=|<|>|≤|≥|≈|~)\s*(" + _NUM + ")", re.I)
R_RE = re.compile(r"(?<![a-z])(?:r|rho|ρ)\s*(=|≈|~)\s*(" + _NUM + ")", re.I)
ES_RE = re.compile(r"effect\s*size\s*(?:of|=|≈|~|:)\s*(" + _NUM + ")", re.I)
# EXTENSION (strict mode only): stricter statistic regexes. t, F and d are matched by the helpers below.
CHI_RE = re.compile(r"(?:chi2|χ2|χ²|chi-square|chi square)\s*(?:\(\s*\d+\s*\))?\s*(=|≈|~)\s*(" + _NUM + ")", re.I)
_T_RE = re.compile(r"(?<![A-Za-z0-9_])t(?:[- ]?(?:statistic|stat|value))?\s*(?:\(\s*\d+(?:\.\d+)?\s*\))?\s*(=|≈|~)\s*(" + _NUM + ")", re.I)
_F_RE = re.compile(r"(?<![A-Za-z0-9_])F(?:[- ]?(?:statistic|stat|value))?\s*(?:\(\s*\d+\s*,\s*\d+\s*\))?\s*(=|≈|~)\s*(" + _NUM + ")")
_OR_NAME = re.compile(r"(?:(?<![A-Za-z0-9_])a?OR|(?i:odds[ -]ratio))(s?)(?![A-Za-z_])")
_OR_WORD = r"\s+(?![-−+]?\.?\d)[^\s,;:()\[\]=<>≤≥]+"            # a word of the same clause that is no number
_OR_VALUE = re.compile(r"(?:\s*\(\s*a?OR\s*\))?(?:\s+(?:of|for)(?:" + _OR_WORD + r"){1,6}?(?=\s+(?:is|was)\s))?"
                       r"(?:\s+(?:of|was|is))?\s*(?:=|≈|~|:|,)?\s*(" + _NUM + ")")
_D_COHEN_RE = re.compile(r"cohen'?s?\s*d\s*(=|≈|~)\s*(" + _NUM + ")", re.I)
_D_BARE_RE = re.compile(r"(?<![A-Za-z0-9_])d\s*(=|≈|~)\s*(" + _NUM + ")", re.I)
_UNIT_WORDS = {"s", "sec", "secs", "second", "seconds", "ms", "min", "mins", "minute", "minutes", "h", "hr", "hrs",
               "hour", "hours", "day", "days", "week", "weeks", "month", "months", "year", "years", "yr", "step",
               "steps", "cycle", "cycles", "onward", "onwards", "k", "mm", "cm", "m", "km", "kg", "g", "mg", "nm",
               "um", "µm", "rpm", "hz", "khz", "units", "unit", "degrees", "deg", "in", "inch", "inches", "ft",
               "lb", "lbs", "mph", "bar", "psi", "v", "w", "a"}
_TIME_CUES = {"from", "at", "after", "before", "until", "till", "since", "when", "time", "by", "to", "up"}


def _followed_by_unit(text: str, end: int) -> bool:
    if text[end:end + 1] in ("%", "°"):
        return True
    m = re.match(r"\s*([A-Za-zµ°]+)", text[end:])
    return bool(m) and m.group(1).lower().strip("°") in _UNIT_WORDS


def _stat_value(rx, text: str, time_cue: bool = False):
    for m in rx.finditer(text):
        if _followed_by_unit(text, m.end()):
            continue
        if time_cue:
            prev = re.findall(r"[A-Za-z]+", text[max(0, m.start() - 14):m.start()])
            if prev and prev[-1].lower() in _TIME_CUES:
                continue
        return _to_float(m.group(2))
    return None


OPS = {"≤": "<=", "≥": ">=", "≈": "=", "~": "=", "==": "="}


def _stated_or(text: str):
    """EXTENSION. (value, the number as written, whether a mention stayed unread) for the first odds ratio a
    text states. "OR" and "aOR" count in capitals only, never the word "or". Read: "OR 2.03", "OR = 2",
    "odds ratio (OR) of 2.03", "the odds ratio was 2.0", "the odds ratio for male sex is 0.82". Anything else
    with a number later in the clause ("ORs 1.2 and 1.4", "odds ratio for snf vs home 1.9") is reported unread."""
    unread = False
    for m in _OR_NAME.finditer(text):
        spelled = m.group(0)[:4].lower() == "odds"
        if not spelled and re.search(r"\d\s*$", text[:m.start()]):
            continue                                        # "2 OR 3 visits", "aged 65 OR 70": the conjunction
        v = None if m.group(1) else _OR_VALUE.match(text, m.end())
        if v and not re.match(r"\s*%", text[v.end():]):     # "OR 95% CI 1.5 to 2.6": a percentage is no odds ratio
            val = _to_float(v.group(1))
            if val is not None:
                return val, v.group(1), unread
        if spelled or m.group(1) or m.group(0)[0] == "a" or re.match(r"\s+(?:of|for|was|is)\s", text[m.end():]):
            unread = unread or bool(re.match(r"(?:[^,;()\[\].]|\.(?=\d))*\d", text[m.end():]))
    return None, None, unread


def parse_stated(claim: dict) -> dict:
    raw = {k: v for k, v in (claim.get("stated") or {}).items() if v is not None}
    st, or_written = {}, None
    for k, v in raw.items():
        if k != "or" and "or" not in raw and _norm_key(k) == "or":    # "OR", "odds_ratio": the odds ratio field
            k = "or"
        if k == "test":
            st[k] = str(v)
        elif k == "p_op":
            st[k] = OPS.get(str(v), str(v)) if str(v) in ("<", "<=", ">", ">=", "=", *OPS) else "="
        else:
            f = _to_float(v)
            if f is not None:
                st[k] = f
                or_written = v if k == "or" else or_written
            if k == "p" and isinstance(v, str) and (m := re.match(r"\s*(<=|>=|<|>|≤|≥)", v)):
                st["p_op"] = OPS.get(m.group(1), m.group(1))
    text = claim.get("text") or ""
    if "p" not in st and (m := P_RE.search(text)):
        st["p"], st["p_op"] = _to_float(m.group(2)), OPS.get(m.group(1), m.group(1))
    if "r" not in st and (m := R_RE.search(text)):
        st["r"] = _to_float(m.group(2))
    if "effect_size" not in st and (m := ES_RE.search(text)):
        st["effect_size"] = _to_float(m.group(1))
    if "d" not in st:
        m = _D_COHEN_RE.search(text)
        v = _to_float(m.group(2)) if m else _stat_value(_D_BARE_RE, text)
        if v is not None:
            st["d"] = v
    if "t" not in st and (v := _stat_value(_T_RE, text, time_cue=True)) is not None:
        st["t"] = v
    if "F" not in st and (v := _stat_value(_F_RE, text)) is not None:
        st["F"] = v
    if "chi2" not in st and (m := CHI_RE.search(text)):
        st["chi2"] = _to_float(m.group(2))
    st.pop("or_tol", None)                                # the tolerance is never the claim file's to set
    if st.get("or") != st.get("or"):                      # NaN states nothing
        del st["or"]
    if "or" in st:                                        # stated as a field: its own digits set the tolerance
        st["or_tol"] = _half_last_digit(or_written)
    else:
        val, written, unread = _stated_or(text)
        if val is not None:
            st["or"], st["or_tol"] = val, _half_last_digit(written)          # the stated number's own rounding
        elif unread:
            st["or_unread"] = True
    st.setdefault("p_op", "=")
    return st


_KEY_ALIAS = {"pvalue": "p", "p_value": "p", "pval": "p", "p_val": "p", "chi_square": "chi2", "chisquare": "chi2",
              "chi_sq": "chi2", "f": "F", "f_stat": "F", "f_statistic": "F", "fstat": "F", "t_stat": "t",
              "t_statistic": "t", "tstat": "t", "rho": "r", "correlation": "r", "pearson_r": "r", "spearman_rho": "r",
              "pearsonr": "r", "tau": "tau", "kendall_tau": "tau", "cohens_d": "d", "cohen_d": "d", "u": "U",
              "u_stat": "U", "u_statistic": "U", "odds_ratio": "or", "oddsratio": "or"}
_TXT_KEYS = (r"p[-_ ]?value|pvalue|p_val|pval|p|chi2|χ2|χ²|chi_?square|chi_?sq|F[-_ ]?stat(?:istic)?|F|"
             r"t[-_ ]?stat(?:istic)?|t|pearson_?r|spearman_?rho|kendall_?tau|tau|rho|r|cohen'?s?_?d|d|U|statistic")
_TXT_RE = re.compile(r"(?<![A-Za-z0-9_])(" + _TXT_KEYS + r")\s*[=:]\s*(?:np\.float(?:64|32)\(\s*)?(" + _NUM + ")", re.I)
_RESULT_CLASS_STAT = (("ttest", "t"), ("pearsonr", "r"), ("spearmanr", "r"), ("kendalltau", "tau"),
                      ("significanceresult", "r"), ("f_oneway", "F"), ("chi2contingency", "chi2"),
                      ("mannwhitney", "U"))


def _statistic_name(test: str, text: str = "") -> str | None:
    """EXTENSION: what a bare 'statistic' is, from the scipy result class in the text or the test name."""
    low = (text or "").lower()
    for k, v in _RESULT_CLASS_STAT:
        if k in low:
            return v
    t = re.sub(r"[^a-z0-9]", "", (test or "").lower())
    for keys, v in ((("ttest", "welch", "student"), "t"), (("anova", "foneway"), "F"), (("chi",), "chi2"),
                    (("kendall",), "tau"), (("corr", "pearson", "spearman"), "r"), (("mannwhitney",), "U")):
        if any(k in t for k in keys):
            return v
    return None


def _norm_key(k: str) -> str:
    k = re.sub(r"[-\s]+", "_", str(k).strip())
    return _KEY_ALIAS.get(k.lower(), _KEY_ALIAS.get(k, k if k in ("F", "U") else k.lower()))


def _text_stats(text: str, test: str) -> dict:
    """EXTENSION: "t = 8.078, p = 0.0004", "p-value: 3e-5", scipy reprs ("statistic=.., pvalue=..")."""
    out: dict[str, float] = {}
    for m in _TXT_RE.finditer(text):
        key = _norm_key(m.group(1).replace(" ", "_"))
        if key == "statistic":                              # unnamed: kept as "statistic" (no rule compares it)
            key = _statistic_name(test, text) or "statistic"
        v = _to_float(m.group(2))
        if v is not None and key not in out:
            out[key] = v
    return out


def _word_rx(name: str):
    """`name` as a whole word of a key or a text: no letter or digit, of any script, on either side."""
    return re.compile(r"(?<![^\W_])" + re.escape(name) + r"(?![^\W_])")


def _model_terms(res: dict, variables):
    """({term: (columns, {stat: value})}, the keys of `res` the terms were read from) for a record holding
    several model terms, nested ({"age": {"or": .., "p": ..}, "C(sex)[T.M]": {..}}) or flat ({"or_age": ..,
    "p_age": .., "p_sex_M": ..}). A term records its own p, and its key names a computation variable (an
    interaction names several; a nested entry that names none, such as an intercept, is a term of no column).
    A key that merely contains a column name is no term (a group mean "mean_age", a count "n_ward_E", a row of
    a correlation matrix, a group level): such a record keeps its own p."""
    vs = sorted({str(v).lower() for v in variables if str(v).strip()}, key=lambda v: (-len(v), v))
    rxs = [(v, _word_rx(v)) for v in vs]
    after = [(len(str(v)), re.compile("_" + re.escape(str(v)) + "(?![^_])", re.I))      # "_<column>" then "_" or the end
             for v in sorted({str(v) for v in variables if str(v).strip()})]

    def columns(key):                                       # every variable in the key, the longest first:
        k, found = key.lower(), []                          # "age" is not read inside "age_group"
        for v, rx in rxs:
            if rx.search(k):
                found.append(v)
                k = rx.sub(" ", k)
        return tuple(sorted(found))
    held: dict = {}
    flat_res = {}
    own_p = any(_norm_key(k) == "p" and not isinstance(v, (dict, list)) for k, v in res.items())
    for k, v in res.items():                                # {column: {level: {stat: ..}}} -> "column[level]"
        if not own_p and isinstance(v, dict) and v and str(k).lower() in vs and all(isinstance(x, dict) and x for x in v.values()) \
                and not all(str(a).lower() in vs for a in v):
            for lk, sub in v.items():
                flat_res[f"{k}[{lk}]"] = sub
        else:
            flat_res[k] = v
    res = flat_res
    for k, v in res.items():
        name = str(k)
        if isinstance(v, dict):
            if not (v and all(str(a).lower() in vs for a in v)):        # keyed by columns: a matrix row, no term
                e = held.setdefault(name, (columns(name), {}, set()))
                e[1].update({_norm_key(a): _fl(b) for a, b in v.items()
                             if isinstance(b, (int, float)) and not isinstance(b, bool)})
                e[2].add(k)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            # "<stat>_<column>[_<level>]": the leftmost column that follows an underscore, the longest at a tie
            at = [(m.start(), -n) for n, rx in after for m in [rx.search(name, 1)] if m]
            if at:
                i = min(at)[0]
                e = held.setdefault(name[i + 1:], (columns(name[i + 1:]), {}, set()))
                e[1][_norm_key(name[:i])] = _fl(v)
                e[2].add(k)
    terms = {n: (c, st) for n, (c, st, _) in held.items() if 0 <= st.get("p", -1) <= 1}
    if len(terms) < 2 or not any(c for c, _ in terms.values()):
        return {}, set()
    used = {k for n in terms for k in held[n][2]}
    used |= {k.split("[", 1)[0] for k in used if isinstance(k, str) and "[" in k}     # the nested column keys
    return terms, used


def _term_level_fits(key: str, own, levels: dict) -> bool:
    """False when the claim names, through a value alias, a level of the term's column and the term is recorded
    for another level. The level a term stands for is what its key ends with ("C(sex)[T.M]", "or_sex_M": M); a
    key that ends with the column's own name ("followup_7d") is the term of a 0/1 column: its positive level."""
    def split(s):
        return [t for t in re.split(r"[\W_]+", str(s).lower()) if t]
    toks = split(key)
    for col, said in levels.items():
        if str(col).lower() not in own or not said:
            continue
        bare = bool(split(col)) and toks[-len(split(col)):] == split(col)
        if not any(str(lv).lower() in _POSITIVE_LEVELS if bare else
                   toks[-len(split(lv)):] == split(lv) or {str(lv).lower(), toks[-1]} <= _POSITIVE_LEVELS
                   for lv in said if toks and split(lv)):
            return False
    return True


def _pick_term(terms: dict, cols, text: str, levels=None):
    """The one term the claim is about, else None. A term fits when the claim names every column in its key
    (an interaction needs all of them). The fitting terms must belong to one column (or one interaction): a
    claim that names two model columns does not say whose p it states. Several terms of one column are its
    levels; the words that only one of them carries must then all be in the text. `levels`: {column: values the
    claim names through a value alias}; a term recorded for another value of that column is not the claim's
    ("women: OR 0.79" is not checked at the term of the men), unless the claim also names the term's own level
    in the record's words ("snf versus discharged home")."""
    named = {str(c).lower() for c in cols}
    cand = [k for k, (own, _) in terms.items() if own and set(own) <= named]
    if len({terms[k][0] for k in cand}) != 1:
        return None
    low = (text or "").lower()

    def at_level(k, own_words):                             # see `levels` above
        if not levels or _term_level_fits(k, terms[k][0], levels):
            return k
        plain = low
        for col, said in levels.items():                    # the claim without its value-alias rewrites
            for lv in sorted(said, key=lambda x: (-len(x), x)):
                plain = plain.replace(f"{col} = {lv}".lower(), " ")
        return k if own_words and all(_word_rx(t).search(plain) for t in own_words) else None

    def words(k):                                           # the key's words outside its column names
        key = k.lower()
        for v in sorted(terms[k][0], key=len, reverse=True):
            key = _word_rx(v).sub(" ", key)
        return {t for t in re.split(r"[\W_]+", key) if len(t) >= 2}
    if len(cand) == 1:
        return at_level(cand[0], words(cand[0]))
    toks = {k: words(k) for k in cand}
    shared = set.intersection(*toks.values())
    hit = [k for k in cand if toks[k] - shared and all(_word_rx(t).search(low) for t in toks[k] - shared)]
    return at_level(hit[0], toks[hit[0]] - shared) if len(hit) == 1 else None


def recorded_stats(comp: dict, cols=(), text: str = "", levels=None) -> dict:
    """`cols`: columns the claim names. A stat recorded per term ({"p": {"age": .., "n_meds": ..}}) is read
    at the one named column that the dict holds. `levels`: see _pick_term."""
    res = comp.get("result")
    test = str(comp.get("test") or comp.get("tool") or "")
    out: dict[str, float] = {}

    def add_text(txt):
        for k, v in _parse_summary_stats(txt).items():      # the paper's parser first
            out.setdefault(k, v)
        for k, v in _text_stats(txt, test).items():
            out.setdefault(k, v)

    def walk(d, depth=0):
        for k, v in d.items():
            key = _norm_key(k)
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.setdefault(key, _fl(v))
            elif isinstance(v, str):
                f = _to_float(v)
                if f is not None:
                    out.setdefault(key, f)
                elif key in ("summary", "text", "result", "output", "stats", "result_summary"):
                    add_text(v)
            elif isinstance(v, dict) and depth < 2 and key not in ("q", "means", "table"):
                hit = [x for k2, x in v.items() if str(k2).lower() in {str(c).lower() for c in cols}]
                if len(hit) == 1 and isinstance(hit[0], (int, float)) and not isinstance(hit[0], bool):
                    out.setdefault(key, _fl(hit[0]))
                walk(v, depth + 1)

    if isinstance(res, str):
        add_text(res)
    elif isinstance(res, dict):
        variables = computation_variables(comp)
        table, (terms, used) = res, _model_terms(res, variables)
        for v in res.values():                              # the term table may sit one level down ("terms": {..})
            if not terms and isinstance(v, dict):
                table, (terms, used) = v, _model_terms(v, variables)
        if not terms:
            table = res
        if terms:                                           # a model: stats are per term, never the first one found
            pick = _pick_term(terms, cols, text, levels)
            rest = {k: v for k, v in table.items() if k not in used}
            if table is not res:
                rest = {**{k: v for k, v in res.items() if v is not table}, **rest}
            walk(rest)
            for k in [k for k in out if k in STAT_KEYS + ("or",)]:    # a model-wide p, statistic or odds ratio
                out.pop(k)                                  # (or one of an entry that is no term) is not a term's
            if pick is None:
                out["_terms"] = "unclear"
            else:
                out.update(terms[pick][1])
        else:
            walk(res)
        if "statistic" in out:
            v = out.pop("statistic")
            out.setdefault(_statistic_name(test) or "statistic", v)
    if "tau" in out:
        out.setdefault("r", out["tau"])
    return {k: v for k, v in out.items() if not isinstance(v, float) or v == v}       # drop NaN


def _args(comp: dict) -> dict:
    """EXTENSION: arguments may be logged as a JSON string."""
    a = comp.get("args", comp.get("arguments"))
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return {}
    return a if isinstance(a, dict) else {}


def _is_error(comp: dict) -> bool:
    res = comp.get("result")
    if comp.get("error"):
        return True
    if res is None or res == {} or res == "":
        return True
    if isinstance(res, str):
        low = res.strip().lower()
        return low.startswith(("error", "rejected", "unknown column", "empty")) or "insufficient data" in low
    return False


_PCT_RE = re.compile(r"(?<![0-9A-Za-z_.])(\d{1,3}(?:\.\d+)?)\s*%(?!\s*(?:CI\b|C\.I|conf|credible|prediction|interval))", re.I)
_COUNT_RE = re.compile(r"(?<![0-9A-Za-z_.])(\d{1,3}(?:,\d{3})+|\d+)\s+(?:of|out of|/)\s+(\d{1,3}(?:,\d{3})+|\d+)(?![0-9]|\.[0-9])", re.I)


def _finite(v) -> bool:
    """A number that is neither a bool, NaN nor infinite (a log may hold "odds_ratio": Infinity)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e300


_TEXT_NUM = re.compile(r"(?<![0-9A-Za-z_.])" + _NUM + r"(?![0-9A-Za-z_])")


def _record_numbers(res, depth=0) -> list:
    """Every finite number in a computation's result (nested up to three levels; numbers written in a text
    value included), for the rate and count checks."""
    out = []
    if isinstance(res, bool):
        return out
    if isinstance(res, (int, float)):
        return [float(res)] if _finite(res) else []
    if isinstance(res, str):
        return [v for v in (_to_float(m.group()) for m in _TEXT_NUM.finditer(res[:20000])) if _finite(v)]
    if depth < 3 and isinstance(res, dict):
        for v in res.values():
            out += _record_numbers(v, depth + 1)
        rows = [r for r in res.values() if isinstance(r, dict) and r and all(_finite(x) for x in r.values())]
        if len(rows) >= 2 and len(rows) == len(res):        # a count table: its row and column totals too
            out += [float(sum(r.values())) for r in rows]
            for k in set().union(*rows):
                out.append(float(sum(r.get(k, 0) for r in rows)))
    elif depth < 3 and isinstance(res, list):
        for v in res[:200]:
            out += _record_numbers(v, depth + 1)
    return out


def _rate_count_check(text: str, comp: dict, covered=()):
    """EXTENSION (strict). (failure or None, flags). Each stated percentage is compared with what the record
    holds: a proportion, a percentage, or a ratio of two counts it holds, to the digits the percentage is
    written with. One the record cannot give is flagged RATE_NOT_RECORDED (a rate is often taken from another
    record). When the claim also cites nothing else and the record holds a single proportion-shaped value that
    differs, the flag still applies: rates and counts are flagged, never failed. A stated count ("392 of 3,000")
    whose numbers the record does not hold is flagged COUNT_NOT_RECORDED."""
    flags, fail = [], None
    bound = lambda g: any(abs(float(g.replace(",", "")) - c) <= 1e-9 for c in covered)     # noqa: E731
    pcts = [m for m in _PCT_RE.finditer(text) if not bound(m.group(1))]
    counts = [m for m in _COUNT_RE.finditer(text) if not all(bound(g) for g in m.groups())]
    if not (pcts or counts):                                # nothing to compare: the record is not walked
        return fail, flags
    nums = _record_numbers(comp.get("result"))
    ints = sorted({int(v) for v in nums if v >= 0 and v == int(v)})
    cands = [v * 100 for v in nums if 0 <= v <= 1] + [v for v in nums if 0 <= v <= 100]
    pos = [i for i in ints if i > 0]

    def ratio(pc, tol):                                     # 100 * a / b within tol of pc for two recorded counts a <= b
        for b in pos[-2000:]:
            i = bisect.bisect_left(pos, (pc - tol) * b / 100)
            if i < len(pos) and pos[i] <= min(b, (pc + tol) * b / 100):
                return True
        return False
    for m in pcts:
        pc, dec = float(m.group(1)), len(m.group(1).partition(".")[2])
        tol = 0.5 * 10 ** -dec + 1e-9
        if not (any(abs(c - pc) <= tol for c in cands) or ratio(pc, tol)):
            flags.append(f"RATE_NOT_RECORDED: the claim states {m.group(0).strip()}; the cited record holds no "
                         f"proportion or counts that give it; check it by hand")
    ints = set(ints)
    for m in counts:
        x, y = (int(g.replace(",", "")) for g in m.groups())
        if x <= y and not ({x, y} <= ints):
            flags.append(f"COUNT_NOT_RECORDED: the claim states {m.group(0).strip()!r}; the cited record does not "
                         f"hold {'both numbers' if not ({x, y} & ints) else 'one of the numbers'}; check it by hand")
    return fail, flags


_Q_RE = re.compile(r"(?<![0-9A-Za-z_])q(?:[- ]?value)?\s*(=|<|≤|<=|≈)\s*(" + _NUM + ")", re.I)


def _q_check(text: str, comp: dict, cols=(), comps=None, groups=frozenset()):
    """EXTENSION (strict). (failure message or None, flags). A stated q ("q = 0.056") against the q values the
    record holds under "q" (a number, a list, or a dict by column, read at the one column the claim names); a
    number kept as text is read. A failure needs every candidate value read and none fitting: an entry the
    script cannot read (a nested entry, a text such as "<0.001") leaves the q unchecked. A stated q that fits
    no value and equals a number the record holds beside its q values (the level the correction ran at, as
    ledger.py records it; "8 of 10 remain below q = 0.05") is that level, not a q value: flagged, not failed."""
    m = _Q_RE.search(text)
    res = comp.get("result")
    rq = res.get("q") if isinstance(res, dict) else None
    if not m or rq is None:
        return None, []
    if isinstance(rq, dict):
        named = {str(c).lower() for c in cols}
        hit = [v for k, v in rq.items() if str(k).lower() in named]
        if not hit and comps:                               # keyed by computation id (ledger.py bh): the one member
            def member(k):                                  # whose own columns the claim names
                vs = {str(v).lower() for v in computation_variables(comps[str(k)])} if str(k) in comps else set()
                own = vs - {str(g).lower() for g in groups}
                return bool(own) and own <= named
            hit = [v for k, v in rq.items() if member(k)]
        raw = hit if len(hit) == 1 else list(rq.values())
    else:
        raw = rq if isinstance(rq, list) else [rq]
    vals, unread = [], False
    for v in raw:
        if isinstance(v, str):
            if re.fullmatch(r"\s*" + _NUM + r"\s*", v):
                v = _to_float(v)
            else:                                           # "<0.001" holds a value the script does not read;
                unread = unread or any(ch.isdigit() for ch in v)        # "fdr_bh" holds none
        elif isinstance(v, (dict, list)) and v:
            unread = True
        if _finite(v):                                      # no bool, NaN, infinity or integer beyond a float
            vals.append(float(v))
    q = _to_float(m.group(2))
    if not vals or q is None:
        return None, []
    op = OPS.get(m.group(1), m.group(1))
    tol = max(_half_last_digit(m.group(2)), 0.02 * abs(q)) + 1e-12      # the stated number's own rounding
    if unread or any(v < q + 1e-12 if op in ("<", "<=") else abs(v - q) <= tol for v in vals):
        return None, []
    beside = [v for d in (res, _args(comp)) for k, v in d.items()
              if _norm_key(k) not in STAT_KEYS + ("q",) and _finite(v) and 0 < v < 1]
    if any(abs(v - q) <= 1e-9 for v in beside):
        return None, [f"Q_LEVEL_NOT_COMPARED: the claim states q {m.group(1)} {m.group(2)}; the cited record holds "
                      f"that number beside its q values (the level of the correction), so it was read as the level "
                      f"and not compared with a q value; check by hand what the claim says at that level"]
    msg = f"stated q {m.group(1)} {m.group(2)}; recorded q {', '.join(f'{v:.3g}' for v in vals[:6])}"
    if len(vals) > 1:                                       # the claim names no single column of several q values
        return None, [f"Q_NOT_MATCHED: {msg}; the claim names no single column of them, so this is not a failure; "
                      f"check by hand"]
    return msg, []


def computation_variables(comp: dict) -> list[str]:
    """The columns a computation used: its "variables", else the column arguments of a raw log row
    (column, col_a, col_b, value_column, group_column, columns, x, y, by...)."""
    v = comp.get("variables")
    if isinstance(v, str) and v:
        return [x.strip() for x in v.split(",") if x.strip()]
    if isinstance(v, (list, tuple)) and v:
        return [str(x) for x in v]
    args = _args(comp)
    out: list[str] = []
    for v in args.values():
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out += [x for x in v if isinstance(x, str)]
    return out


_TEST_FAMILIES = [
    ("ttest", "t test", "welch", "student"), ("mannwhitney", "wilcoxon", "rank sum", "ranksum", "mann whitney"),
    ("corr", "pearson", "spearman", "kendall"), ("anova", "f oneway", "foneway"), ("kruskal",),
    ("chi", "contingency"), ("regress", "logit", "logistic", "ols"),
]


def _same_test(a: str, b: str) -> bool:
    """EXTENSION: loose test-family match ("Mann-Whitney" = "mannwhitneyu", "Welch t-test" = "ttest")."""
    na, nb = re.sub(r"[^a-z]", "", a), re.sub(r"[^a-z]", "", b)
    if na and nb and (na in nb or nb in na):
        return True
    for fam in _TEST_FAMILIES:
        keys = [re.sub(r"[^a-z]", "", k) for k in fam]
        if any(k in na for k in keys) and any(k in nb for k in keys):
            return True
    return False


def _p_ineq_mismatch(claimed: float, op: str, rec: float) -> str | None:
    """EXTENSION: the paper's rule compares point values; a stated bound is wrong only if the record
    violates it (e.g. "p < 0.01" against a recorded 0.03)."""
    ok = {"<": rec < claimed, "<=": rec <= claimed, ">": rec > claimed, ">=": rec >= claimed}[op]
    return None if ok else f"stated p {op} {claimed}, recorded p = {rec}"


# ---------------------------------------------------------------- audit
def _rel_off(a: float, b: float, rel: float = 0.02, absol: float = 0.05) -> bool:
    return abs(abs(a) - abs(b)) > max(absol, rel * abs(b))


# ---------------------------------------------------------------- EXTENSION: column-name resolution layer
# The paper's resolver (_claim_variables) is frozen. This layer prepares the text it sees and corrects its
# known failure modes on schemas it was not built for.
COMMON_WORD_COLUMNS = {
    "group", "type", "state", "level", "value", "rate", "count", "time", "date", "name",
    "order", "size", "area", "range", "score", "stage", "grade", "mode", "kind", "sort", "source",
    "label", "period", "unit", "flag", "code", "key"}
_Q = "\"'`“”‘’"


def _has_code_cue(text: str, col: str) -> bool:
    c = re.escape(col)
    return bool(re.search(
        rf"[`\"'“‘]{c}[`\"'”’]|\b(?:column|variable|feature|field|attribute)s?\s+[{_Q}]?{c}(?![0-9A-Za-z_])|"
        rf"(?<![0-9A-Za-z_]){c}[{_Q}]?\s+(?:column|variable|feature|field|attribute)\b|"
        rf"(?<![0-9A-Za-z_]){c}\s*==?(?!=)|"
        rf"\b(?:by|across|per|between|among|within|independent\s+of|associated\s+with|correlated\s+with|related\s+to|"
        rf"linked\s+to|depends?\s+on|dependent\s+on|effect\s+of)\s+(?:the\s+|each\s+)?{c}(?:e?s)?(?![0-9A-Za-z_])", text, re.I))


def _plural_forms(w: str) -> list[str]:
    forms = [w + "s", w + "es"]
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        forms.append(w[:-1] + "ies")
    return forms


def _subseq(small: list[str], big: list[str]) -> bool:
    n = len(small)
    return n > 0 and any(big[i:i + n] == small for i in range(len(big) - n + 1))


def resolve_columns(text: str, columns: list[str], ledger: dict, flags: list[str], plurals: bool = True, no_plural=frozenset()) -> set[str]:
    """Columns named in `text`: the paper's resolver run on a prepared text, then corrected for
    (a) a short column hiding a longer one, (b) aliases / simple plurals / slashes, (c) ordinary English
    words that are also column names."""
    columns = [c for c in dict.fromkeys(map(str, columns)) if c]
    if not text or not columns:
        return set()
    lower_cols = {c.lower() for c in columns}
    t = text
    # phrases the ledger says never name a column ("discharges" meaning patients, not `discharge_to`)
    nc = ledger.get("not_columns")
    for ph in sorted((x for x in (nc if isinstance(nc, list) else []) if isinstance(x, str) and x.strip()), key=len, reverse=True):
        t = re.sub(r"(?<![0-9A-Za-z_])" + r"\s+".join(map(re.escape, ph.split())) + r"(?![0-9A-Za-z_])", " ; ", t, flags=re.I)   # a break, so the words around it do not join
    via_alias: set[str] = set()
    # (b) aliases from the ledger: {"bmi": ["body mass index"]}
    # longest phrase first across all columns, so "process temperature" wins over "temperature" in any key order
    pairs = [(str(ph), col) for col, phrases in (ledger.get("aliases") or {}).items() if col in columns
             and isinstance(phrases, (str, list, tuple))
             for ph in ([phrases] if isinstance(phrases, str) else phrases) if isinstance(ph, str) and ph.strip()]
    for ph, col in sorted(pairs, key=lambda x: len(x[0]), reverse=True):
        rx = re.compile(r"(?<![0-9A-Za-z_])" + r"\s+".join(map(re.escape, ph.split())) + r"(?![0-9A-Za-z_])", re.I)
        if rx.search(t):
            via_alias.add(col)
            t = rx.sub(lambda m, c=col: c, t)
    # only a column whose every content token occurs in the text can match; dropping the rest first gives the
    # same result and avoids compiling a regex per column per claim on wide data. A name with no content token
    # ("id", "K") is kept. The second pass adds the kept names to the text searched: a plural is rewritten to
    # its column's name below, and that name can complete another column's match.
    ctoks = {c: _column_content_tokens(c, keep_index_tokens=True) for c in columns}

    def _can_match(c, hay):
        return all(tok in hay or any(f in hay for f in _plural_forms(tok)) for tok in ctoks[c])

    hay = t.lower()
    hay += " " + " ".join(c for c in columns if _can_match(c, hay)).lower()
    columns = [c for c in columns if _can_match(c, hay)]
    if not columns:
        return set()
    lower_cols = {c.lower() for c in columns}
    # (b) simple plurals of single-token column names
    if plurals:
        for col in columns:
            if col in no_plural:
                continue
            toks = _column_content_tokens(col, keep_index_tokens=True)
            if len(toks) == 1 and toks[0].isalpha() and len(toks[0]) >= 3:
                for pl in _plural_forms(toks[0]):
                    if pl in lower_cols:
                        continue
                    t = re.sub(r"(?<![0-9A-Za-z_])" + re.escape(pl) + r"(?![0-9A-Za-z_])", lambda m, c=col: c, t, flags=re.I)
    # (b) slashes are separators; a column that itself contains "/" is matched under an underscore spelling
    norm = {c: c.replace("/", "_") for c in columns}
    inv = {v: k for k, v in norm.items()}
    for c in columns:
        if "/" in c:
            t = re.sub(re.escape(c), norm[c], t, flags=re.I)
    t = t.replace("/", " ")
    found = {inv[n] for n in _claim_variables(t, list(inv), paraphrase=True)}
    # (a) a longer column whose token sequence contains a found short column's tokens wins over it
    tl = t.lower()
    toks = {c: _column_content_tokens(norm[c], keep_index_tokens=True) for c in columns}
    for short in sorted(found):
        for long_ in columns:
            if long_ == short or len(toks[long_]) <= len(toks[short]) or not _subseq(toks[short], toks[long_]):
                continue
            lp = _contiguous_tokens_pattern(toks[long_])
            lspans = [m.span() for m in lp.finditer(tl)]
            if toks[long_][-1].isalpha() and len(toks[long_][-1]) >= 3:
                for pl in _plural_forms(toks[long_][-1]):
                    lspans += [m.span() for m in _contiguous_tokens_pattern(toks[long_][:-1] + [pl]).finditer(tl)]
            if not lspans:
                continue
            sp = _contiguous_tokens_pattern(toks[short]) if toks[short] else None
            vp = re.compile(rf"(?<![0-9a-z_]){re.escape(norm[short].lower())}(?![0-9a-z_])")
            sspans = [m.span() for m in vp.finditer(tl)] + ([m.span() for m in sp.finditer(tl)] if sp else [])
            if any(any(ls <= s0 and e0 <= le for ls, le in lspans) for s0, e0 in sspans):
                found.add(long_)
                if all(any(ls <= s0 and e0 <= le for ls, le in lspans) for s0, e0 in sspans):
                    found.discard(short)
    # an identifier column binds only when the claim writes its exact name (or an alias the ledger declares)
    for col in sorted(found):
        if col in (ledger.get("id_columns") or ()) and col not in via_alias and not re.search(
                r"(?<![0-9A-Za-z_])" + re.escape(col) + r"(?![0-9A-Za-z_])", text, re.I):
            found.discard(col)
    # (c) ordinary English words that are column names need a code-like cue
    for col in sorted(found):
        if col.lower() in COMMON_WORD_COLUMNS and col not in via_alias and not _has_code_cue(text, col):
            found.discard(col)
            flags.append(f"COMMON_WORD_COLUMN_IGNORED: {col!r} is an ordinary English word; it was not read as the "
                         f"column (write `{col}` or 'the {col} column' to bind it)")
    return found


def _label_groups(args: dict, groups: list[str]) -> set[str]:
    """Group columns named by value in a computation's arguments (group_a="HDF", group_b="none", ...)."""
    low = {g.lower(): g for g in groups}
    out = set()
    for v in args.values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x.lower() in low:
                out.add(low[x.lower()])
    return out


def _levels(comp: dict) -> bool | None:
    """True if an omnibus test compared more than 2 groups, False if exactly 2, None if unknown."""
    res = comp.get("result")
    if not isinstance(res, dict):
        return None
    k, dof = res.get("k"), res.get("dof")
    if isinstance(k, (int, float)):
        return k > 2
    if isinstance(dof, (int, float)):
        return dof > 1
    return None


_UP = re.compile(r"\b(higher|highest|greater|greatest|larger|largest|bigger|elevated|increased?|raised|longer|older|"
                 r"heavier|hotter|warmer)\b", re.I)
_DOWN = re.compile(r"\b(lower|lowest|smaller|smallest|reduced|decreased?|shorter|younger|lighter|cooler|colder)\b", re.I)
_BOUND = re.compile(r"\b(?:less|more|fewer|greater|lower|higher|smaller|larger)\s+than\s+[<>=~]?\s*[\d.]", re.I)
# how often the outcome occurs ("fewer HDF failures", "less likely to fail"), not which group mean is higher.
# Group "up" is set when the wording says more often; group "count" when it counts events instead of rating them.
_FREQ = re.compile(r"\b(?P<up>(?=more|likelier))?(?:rarer|likelier|(?:more|less)\s+(?:likely|common|frequent(?:ly)?|"
                   r"often|prone)|(?P<count>fewer|(?:more|less)\s+(?:[\w-]+\s+){0,2}(?:failures?|cases?|events?|"
                   r"incidents?|defects?|errors?|faults?)))\b", re.I)


def _strip_bounds(text: str) -> str:
    """Remove "less than 0.001" and the like, so a bound on p is not read as a direction or a frequency."""
    return _BOUND.sub(" ", text or "")


_COMPARATIVE = re.compile(r"\b(higher|lower|greater|smaller|larger|more|less|than|highest|lowest|largest|smallest)\b",
                          re.I)


def _directional(text: str, quantities=()) -> bool:
    """A comparative claim (for the omnibus rule); a bound on p ("p less than 0.05") does not count, and neither does
    a superlative that describes one of `quantities`: numbers the claim binds to a record place outside any group."""
    def keep(m):
        n = _to_float(m.group(1).rstrip(".,"))              # "... count 3.3." ends the sentence
        return " " if n is not None and any(abs(n - q) <= 1e-12 * max(1.0, abs(q)) for q in quantities) else m.group(0)
    return bool(_COMPARATIVE.search(_SUPERLATIVE_QUANTITY.sub(keep, _strip_bounds(text))))


def _record_quantities(st_raw: dict, cid=None, comps=None) -> list:
    """The numbers `stated.at` binds to a top-level place of the audited record ("min_expected", never
    "<group>.mean", never a place of a second cited record: that one may hold a single group's number)."""
    at = st_raw.get("at")
    if not isinstance(at, dict):
        return []
    out = []
    for k, v in at.items():
        rid, path = _split_ref(k, comps or {})
        if isinstance(path, str) and (rid is None or rid == str(cid)) and not re.search(r"[.\s:]", path.strip()):
            out += [_to_float(w) for w in (v if isinstance(v, list) else [v])
                    if isinstance(w, (str, int, float)) and not isinstance(w, bool)]
    return [x for x in out if x is not None]


# "smallest expected count 3.3", "largest d = 0.43": a superlative, a few words, a number
# The words between may not hold a second superlative ("highest in snf and smallest count 3.3"): that one stays.
_SUPERLATIVE = r"(?:highest|lowest|largest|smallest)\b"
_SUPERLATIVE_QUANTITY = re.compile(r"\b" + _SUPERLATIVE + r"\s+(?:(?!" + _SUPERLATIVE + r")[^\s\d,;:()=]+(?:\s+|(?=[=:])))"
                                   r"{0,5}(?:[=:(]\s*)?([-−]?\.?\d[\d.,]*)", re.I)


_NEG = re.compile(r"\b(?:not|no|never|neither|nor|cannot)\b|n't", re.I)
# a direction word that describes a rate, a risk, an effect or a p ("higher HDF rate", "the HDF rate is higher",
# "larger effect") says nothing about which group mean is higher, unless the tested column is itself the rate
_RATE_NOUN = r"(rates?|risks?|odds|probability|likelihood|incidence|share|proportion|frequency|chance|prevalence)"
_NOT_A_MEAN = re.compile(r"\s+(?:(?:[\w-]+\s+){0,2}" + _RATE_NOUN + r"|(?:[\w-]+\s+)?(?:effects?|differences?|gap|"
                         r"variance|variability|spread)|p(?:-?\s?values?)?)(?![0-9A-Za-z_])", re.I)
_RATE_BEFORE = re.compile(r"\b" + _RATE_NOUN + r"\b[^,;:()]{0,30}$", re.I)
_DASH = "\\-\u2010-\u2015"                                               # hyphen and its typographic variants
_POSITIVE_LEVELS = {"1", "1.0", "true", "yes", "y", "positive", "pos"}
_NEGATIVE_LEVELS = {"0", "0.0", "false", "no", "n", "negative", "neg", "rest", "none", "other", "others"}
_REF_CUE = (r"(?:than(?!\s+(?:[\d.$€£~≈<>]|twice|double|half|expected|average|usual|normal|overall|baseline|"
            r"the\s+(?:average|mean|median|overall)))|compared\s+(?:with|to)|relative\s+to|versus|vs\.?|unlike|against)")
_REF_FILL = r"(?:in|for|among|within|the|those|that|these|of|with|a|an|all|any|other|is|are|was|were|it|they|group|groups)"
_REF_RE = re.compile(rf"\b{_REF_CUE}\s+(?:{_REF_FILL}\s+)*$")           # "than in the " + group: the reference group
_REF_NEAR_RE = re.compile(rf"\b{_REF_CUE}\b[^,;:()]*$")                 # a cue earlier in the same clause: unclear
_NEG_PREFIX_RE = re.compile(rf"(?:\bnon[{_DASH}\s]?|\bnot\s+|\bno\s+|\bwithout\s+(?:an?\s+|any\s+)?)$")
_NEG_SUFFIX_RE = re.compile(rf"[{_DASH}\s](?:free|negative|neg)(?![0-9a-z_])")          # "HDF-free", "HDF-negative"
_VALUE_RE = re.compile(r"[\"'`]?(?:\s*(?:==?|:)\s*[\"'`]?([0-9a-z.]+?)[\"'`]?|\s+(0|1|true|false))(?![0-9a-z_.])")
_LEVEL_NOUNS = ("type", "group", "variant", "class", "level", "grade", "arm", "category", "cohort", "cluster",
                "segment", "version", "site", "line", "shift", "sex", "gender")
_GENERIC_LABELS = COMMON_WORD_COLUMNS | {"target", "class", "outcome", "status", "result", "response", "category",
                                         "y", "cluster", "segment", "cohort", "arm", "variant"}


def _two_group_means(comp: dict, columns=frozenset()):
    """(level_a, value_a, level_b, value_b, source) from a two-group record, else None. Reads ledger.py's
    mean_a/mean_b (or median_a/median_b) with group_a/group_b; else a "means" dict with exactly two levels, or
    exactly two "mean_<level>" keys (not in a correlation record, and not "mean_<column>" for a name in
    `columns`: that is a column's mean, not a group's); else a signed t with args group_a/group_b
    (convention: t > 0 means group_a is higher)."""
    res = comp.get("result")
    if not isinstance(res, dict):
        return None
    args = _args(comp)                      # arguments may be logged as a JSON string

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

    for a, b in (("mean_a", "mean_b"), ("median_a", "median_b")):
        if num(res.get(a)) and num(res.get(b)):
            la, lb = (args.get(k) if res.get(k) is None else res[k] for k in ("group_a", "group_b"))
            return (str("a" if la is None else la), _fl(res[a]), str("b" if lb is None else lb), _fl(res[b]), a[:-2])
    m = res.get("means", res.get("group_means"))
    if not isinstance(m, dict) and not any(_norm_key(k) in ("r", "tau") for k in res):
        # {"mean_treatment": 56.0, "mean_control": 50.0}
        # "mean_treatment" or "mean1": the level follows "mean"
        m = {k[4:].lstrip("_"): v for k, v in res.items() if isinstance(k, str) and k.lower().startswith("mean")
             and k[4:].lstrip("_") and k[4:].lstrip("_").lower() not in columns
             and k[4:].lstrip("_").lower() not in ("diff", "difference", "delta", "a", "b", "s")}
    if isinstance(m, dict) and len(m) == 2 and all(num(v) for v in m.values()):
        (la, ma), (lb, mb) = m.items()
        return (str(la), _fl(ma), str(lb), _fl(mb), "mean")
    t = res.get("t")
    if num(t) and t != 0 and args.get("group_a") is not None and args.get("group_b") is not None:
        return (str(args["group_a"]), 1.0 if t > 0 else 0.0, str(args["group_b"]), 0.0 if t > 0 else 1.0, "t")
    return None


def _level_proportions(comp: dict):
    """{level: proportion} from a per-level record ({"0": {"n": 1475, "rate": 0.16}, "1": {...}}), None if the
    result is not one, and {} if it is but no single shared numeric key lies in [0, 1] (so none is a proportion)."""
    res = comp.get("result")
    lv = {str(k): v for k, v in res.items() if isinstance(v, dict)} if isinstance(res, dict) else {}
    if len(lv) < 2:
        return None

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

    shared = set.intersection(*[{k for k, v in d.items() if num(v)} for d in lv.values()])
    props = [k for k in shared if all(0 <= d[k] <= 1 for d in lv.values())]
    return {k: float(d[props[0]]) for k, d in lv.items()} if len(props) == 1 else {}


def _table_candidates(comp: dict):
    """[(group column, other column, the other's (positive, negative) level, {group level: share of the other's
    positive level}, whether the group's own levels are 0/1 too)] from a 2x2 count table ({"table": {row:
    {col: n}}}, rows = args col_a, columns = col_b). Each column is tried as the grouping; the other must have
    one positive and one negative level (1/0, yes/no)."""
    res, args = comp.get("result"), _args(comp)             # arguments may be logged as a JSON string
    tab = res.get("table") if isinstance(res, dict) else None
    a, b = args.get("col_a"), args.get("col_b")
    if not (isinstance(tab, dict) and len(tab) == 2 and all(isinstance(r, dict) and len(r) == 2 for r in tab.values())
            and isinstance(a, str) and isinstance(b, str) and a.lower() != b.lower()):
        return []
    cells = {(str(r), str(c)): v for r, row in tab.items() for c, v in row.items()}
    rows, cols = sorted({k[0] for k in cells}), sorted({k[1] for k in cells})
    if len(rows) != 2 or len(cols) != 2 or len(cells) != 4 or not all(_finite(v) and v >= 0 for v in cells.values()):
        return []                                           # not a full 2x2 grid of counts

    def signs(levels):                                      # (positive level, negative level) of a 0/1 column, else None
        pos, neg = ([lv for lv in levels if lv.lower() in s] for s in (_POSITIVE_LEVELS, _NEGATIVE_LEVELS))
        return (pos[0], neg[0]) if len(pos) == 1 and len(neg) == 1 else None
    out = []
    for group, other, glv, olv, key in ((a, b, rows, cols, lambda x, y: (x, y)), (b, a, cols, rows, lambda x, y: (y, x))):
        sg = signs(olv)
        tots = {lv: sum(cells[key(lv, o)] for o in olv) for lv in glv}
        if sg and all(t > 0 for t in tots.values()):
            out.append((group, other, sg, {lv: cells[key(lv, sg[0])] / tots[lv] for lv in glv}, signs(glv) is not None))
    return out


def _name_rx(name: str, plural: bool = True):
    """A column or level name as it may be written in prose: "high_progression" matches "high progression",
    "high-progression" and a simple plural."""
    toks = [t for t in re.split(r"[^0-9a-z]+", str(name).lower()) if t]
    if not toks:
        return None
    return re.compile(r"(?<![0-9a-z_])" + rf"[\s_{_DASH}]*".join(map(re.escape, toks))
                      + (r"(?:e?s|e?d)?" if plural and toks[-1].isalpha() else "") + r"(?![0-9a-z_])")


def _group_mentions(low: str, la: str, lb: str, gcols, ledger: dict, every: bool = False) -> list:
    """Where the claim names one of the two groups: [(start, end, index of the level, start of its "non-" or
    "without" prefix or None)], in text order. A 0/1 (yes/no, true/false, one-vs-rest) label is read from its
    column name ("in HDF", "non-HDF", "without HDF", "HDF = 0"); other levels from their own names ("in the
    control group", "Type L"). `every`: the label columns include the outcome whose rate the record holds, and
    the record does not say which of them owns the levels; a 0/1 label is then read only if the claim names every
    one of them, so that the outcome alone ("... more likely to be readmitted") is never taken for the group."""
    found = []
    ll = [la.lower(), lb.lower()]
    pos = [lv in _POSITIVE_LEVELS for lv in ll]
    binary = pos[0] != pos[1] and ll[pos.index(False)] in _NEGATIVE_LEVELS
    labels = []                                             # (regex, is the label column's own name, the column)
    for g in sorted(gcols or ()):
        generic = str(g).lower() in _GENERIC_LABELS
        labels.append((_name_rx(g), not generic, g))
        phrases = (ledger.get("aliases") or {}).get(g) or []
        for ph in ([phrases] if isinstance(phrases, str) else phrases):
            labels.append((_name_rx(ph), True, g))
    labels = [x for x in labels if x[0] is not None]
    if binary:
        ipos = pos.index(True)
        seen = set()
        for rx, own, g in labels:
            for m in rx.finditer(low):
                v = _VALUE_RE.match(low, m.end())
                val = (v.group(1) or v.group(2)) if v else None
                known = val in _POSITIVE_LEVELS | _NEGATIVE_LEVELS
                if known and ("=" in v.group() or val in ll or not val.isalpha()) and not re.match(r"\s*=", low[v.end():]):
                    neg = _NEG_PREFIX_RE.search(low[:m.start()])                 # "without followup_7d = 1"
                    idx = ipos if val in _POSITIVE_LEVELS else 1 - ipos
                    found.append((m.start(), v.end(), 1 - idx if neg else idx, neg.start() if neg else None))
                elif v and ("=" in v.group() or (known and val.isalpha())):   # "discharge_to = snf", "HDF: n = 115": not a level
                    continue
                elif own:                                   # "group", "status": only with an explicit value
                    neg = _NEG_PREFIX_RE.search(low[:m.start()])
                    suf = None if neg else _NEG_SUFFIX_RE.match(low, m.end())
                    found.append((m.start(), suf.end() if suf else m.end(), 1 - ipos if neg or suf else ipos,
                                  neg.start() if neg else None))
                else:
                    continue
                seen.add(g)
        if every and (len(seen) < 2 or seen != set(gcols)):
            return []
    else:
        cue = "|".join([x[0].pattern for x in labels] + [rf"(?<![0-9a-z_]){n}s?" for n in _LEVEL_NOUNS])
        if getattr(_name_rx(ll[0]), "pattern", 0) == getattr(_name_rx(ll[1]), "pattern", 1):
            return []                                       # ">50K" and "<=50K" read the same in prose: cannot place
        for i, lv in enumerate(ll):
            rx = _name_rx(lv)
            if rx is None or lv in ("rest", "none", "other", "others") or (la, lb) == ("a", "b"):
                continue                                    # nothing to search for (unnamed groups, "rest")
            if len(lv) >= 2 and not lv.replace(".", "").isdigit() and lv not in _POSITIVE_LEVELS | _NEGATIVE_LEVELS:
                for m in rx.finditer(low):
                    neg = _NEG_PREFIX_RE.search(low[:m.start()])
                    found.append((m.start(), m.end(), 1 - i if neg else i, neg.start() if neg else None))
            else:                                           # "L", "B", "4": only next to its label ("Type L")
                for m in re.finditer(rf"(?:{cue})\s*(?:==?|:)?\s*[\"'`]?({re.escape(lv)})[\"'`]?(?![0-9a-z_.])", low):
                    found.append((m.start(), m.end(), i, None))
    found.sort(key=lambda f: (f[3] if f[3] is not None else f[0], f[0] - f[1]))
    out = []
    for f in found:                                         # drop a mention that lies inside an earlier one
        if not out or (f[3] if f[3] is not None else f[0]) >= out[-1][1]:
            out.append(f)
    return out


def _focus(low: str, mentions: list, also=()):
    """The group a claim is about, from _group_mentions: its index (0 or 1), None when the mentions do not settle
    it, or (as text) the reason the reading is unsafe. `also`: mentions of another column, whose own "no X" is
    no negation of this one."""
    spans = [(m[0] if m[3] is None else m[3], m[1]) for m in mentions]
    cover = spans + [(m[0] if m[3] is None else m[3], m[1]) for m in also]
    for s0, _ in spans:                                     # "that did not have HDF", "never received a follow-up"
        clause = max([s0 - 45, 0] + [x.end() for x in re.finditer(r"[,;:()]", low[:s0])])
        if any(not any(a <= n.start() < b for a, b in cover) for n in _NEG.finditer(low, clause, s0)):
            return "a negation stands before the group the claim names; check the direction by hand"
    focus = None
    for k, (start, _, idx, neg_start) in enumerate(mentions):
        before = low[:start if neg_start is None else neg_start]
        if _REF_RE.search(before):
            implied = 1 - idx                               # "than in X": X is the reference, the other is meant
        elif _REF_NEAR_RE.search(before):
            if k == 0:
                break
            continue
        else:
            implied = idx
        if focus is None:
            focus = implied
        elif focus != implied:
            return None
    return focus


def apply_level_aliases(text: str, ledger: dict, used=None) -> str:
    """EXTENSION. Rewrite everyday words for a category value as "column = value", from the ledger's
    `level_aliases` ({"discharge_to": {"snf": ["skilled nursing facility"]}}), longest phrase first, in one pass
    (a replacement is never read again). A negated phrase ("not treated", "without follow-up") is left as written.
    `used`: a list that receives the (column, value) of every rewrite made."""
    la = ledger.get("level_aliases")
    pairs = {" ".join(ph.lower().split()): (col, lv) for col, lvs in (la.items() if isinstance(la, dict) else ())
             if isinstance(lvs, dict) for lv, phs in lvs.items()
             for ph in ([phs] if isinstance(phs, str) else phs if isinstance(phs, list) else []) if isinstance(ph, str) and ph.strip()}
    if not pairs or not isinstance(text, str):
        return text
    phs = sorted(pairs, key=len, reverse=True)
    rx = re.compile(r"(?<![0-9A-Za-z_])(?:" + "|".join("(" + r"\s+".join(map(re.escape, ph.split())) + ")"
                    for ph in phs) + r")(?![0-9A-Za-z_])", re.I)

    def rep(m):
        clause = max([m.start() - 45, 0] + [x.end() for x in re.finditer(r"[,;:()]", text[:m.start()])])
        if _NEG.search(text, clause, m.start()) or _NEG_PREFIX_RE.search(text[:m.start()].lower()):
            return m.group()
        col, lv = pairs[phs[m.lastindex - 1]]
        if used is not None:
            used.append((col, lv))
        return f"{col} = {lv}"
    return rx.sub(rep, text)


def _direction_check(text: str, comp: dict, gcols=(), stated_dir=None, ledger=None, grouped=False):
    """EXTENSION. For a directional claim citing a two-group comparison, compare the stated direction with the
    recorded group means. Returns (verdict, detail): verdict is "ok", "mismatch" or "unchecked"; None if the
    claim states no direction or the record is not a two-group comparison. A wrong "mismatch" costs more than
    an "unchecked", so anything unclear (negation, both directions, a group it cannot place) is "unchecked"."""
    low = text.lower()
    tested = {t.rstrip("s") for v in computation_variables(comp) for t in re.split(r"[^0-9a-z]+", str(v).lower())}
    gm = _two_group_means(comp, {str(c).lower() for k in ("columns", "derived") for c in (ledger or {}).get(k) or ()})
    props = _level_proportions(comp) if gm is None else None
    if gm is None and props is None and not comp.get("_from_table"):
        # a 2x2 count table: read with each column as the grouping. The share compared is that of the level of
        # the OTHER column that the claim names ("readmitted": positive; "not readmitted", "y = 0": negative).
        # With two 0/1 columns the claim must name both: one named alone may be the outcome ("patients who
        # missed their visit were readmitted more often"), and nothing then says which group is meant.
        got, unread = [], None
        for grp, other, (opos, oneg), shares, both01 in _table_candidates(comp):
            om = _group_mentions(low, opos, oneg, {other}, ledger or {})
            of = _focus(low, om, _group_mentions(low, *shares, {grp}, ledger or {})) if om else (None if both01 else 0)
            r = _direction_check(text, {"_from_table": True, "variables": computation_variables(comp),
                                        "result": {lv: {"share": v if of != 1 else 1 - v} for lv, v in shares.items()}},
                                 {grp}, stated_dir, ledger, grouped)
            if r and isinstance(of, str):                   # a negation before the other column's name
                return ("unchecked", of)
            if r and of not in (0, 1):                      # the other column's level is not named, or not clear
                unread = unread or (grp, other)
            elif r:
                got.append((r, f"count table read by {grp}: share of {other} = {oneg if of else opos}"))
        sure = [x for x in got if x[0][0] != "unchecked"]   # a reading that could not place the groups says nothing
        if len({r[0] for r, _ in sure}) == 1:
            (verdict, detail), how = sure[0]
            return (verdict, f"{detail} ({how})" if detail else detail)
        if sure:
            return ("unchecked", "the count table reads both ways for this claim; check the direction by hand")
        if unread:
            return ("unchecked", f"the claim must name the level of both columns of the count table ({unread[0]!r} "
                                 f"and {unread[1]!r}: by name, alias or value) for its direction to be checked; "
                                 f"check the direction by hand")
        if got:
            return got[0][0]

    def about_means(m):                                     # False for "higher HDF rate", "larger effect", "lower p"
        def tested_rate(noun):                              # a per-level proportion record holds the rate itself
            return props is not None or noun.lower().rstrip("s") in tested
        after, before = _NOT_A_MEAN.match(text, m.end()), _RATE_BEFORE.search(text[:m.start()])
        if after and not (after.group(1) and tested_rate(after.group(1))):
            return False
        return not before or tested_rate(before.group(1))

    hits = [(m.start(), rx is _UP) for rx in (_UP, _DOWN) for m in rx.finditer(text)
            if about_means(m) and not _BOUND.match(text, m.start())]
    # for a proportion, how often IS the direction ("less likely"); a count of events ("fewer") is not one
    freq = [m for m in _FREQ.finditer(text) if not _BOUND.match(text, m.start())] if props is not None else []
    counted = any(m.group("count") for m in freq)
    if not counted:
        hits += [(m.start(), m.group("up") is not None) for m in freq]     # in `hits`, so a negation is seen below
    ups = {u for _, u in hits}
    if stated_dir not in ("higher", "lower") and not ups and not counted:
        return None
    if props == {}:
        return ("unchecked", "the record holds no group means and no single per-level proportion, so the stated "
                             "direction was not checked")
    if props:
        levels = list(props)
        if len(levels) > 2:                                 # compare the two levels the claim mentions
            pairs = [(a, b) for i, a in enumerate(levels) for b in levels[i + 1:]
                     if {m[2] for m in _group_mentions(low, a, b, gcols, ledger or {}, every=True)} == {0, 1}]
            levels = list(pairs[0]) if len(pairs) == 1 else []
        if len(levels) != 2:
            return ("unchecked", "the record has more than two levels and the claim does not name exactly two of them")
        gm = (levels[0], props[levels[0]], levels[1], props[levels[1]], "proportion")
    if gm is None:                                          # a two-group test by its name, or by what it recorded
        test = re.sub(r"[^a-z]", "", str(comp.get("test") or comp.get("tool") or "").lower())
        rec = recorded_stats(comp)                          # keys as _norm_key leaves them: "h", "w" in lower case
        if any(k in test for k in ("ttest", "welch", "student", "mannwhitney", "wilcoxon", "ranksum")) or (
                grouped and "r" not in rec and any(k in rec for k in ("t", "U", "z", "h", "w", "statistic"))):
            return ("unchecked", "the record holds no group means, so the stated direction was not checked")
        return None
    la, ma, lb, mb, src = gm
    mentions = _group_mentions(low, la, lb, gcols, ledger or {}, every=props is not None and not comp.get("_from_table"))
    if stated_dir in ("higher", "lower"):
        up = stated_dir == "higher"
        if len(ups) == 1 and up not in ups and not _NEG.search(text):
            return ("unchecked", f"stated.direction says {stated_dir!r} and the claim's own word says the opposite; "
                                 "make them agree")
    else:
        if len(ups) == 2:
            return ("unchecked", "the claim uses both a 'higher' and a 'lower' word; state one direction per claim")
        if counted:
            return ("unchecked", "the claim counts events ('fewer', 'more failures'); the recorded proportions do not "
                                 "settle a count, so the direction was not checked")
        if props is None and _FREQ.search(_strip_bounds(text)):
            return ("unchecked", "the claim says how often the outcome occurs ('fewer', 'less likely'), not which "
                                 "group mean is higher; check the direction by hand")
        up = ups.pop()
        prefixes = [(m[3], m[0]) for m in mentions if m[3] is not None]     # "no HDF", "not converted": not a negation
        for start, _ in hits:
            clause_start = max([start - 45] + [x.end() for x in re.finditer(r"[,;:()]", text[:start])])
            for n in _NEG.finditer(text, max(0, clause_start), start):
                if not any(s <= n.start() < e for s, e in prefixes):
                    return ("unchecked", "the direction word is negated; check the direction by hand")
    word = "higher" if up else "lower"
    focus = _focus(low, mentions)
    if isinstance(focus, str):
        return ("unchecked", focus)
    if focus is None:
        how = "name the grouping column and the outcome column" if props else "name the group"
        return ("unchecked", f"cannot tell which group ({la!r} or {lb!r}) the claim says is {word}; {how} "
                             f"as the record does, or check the direction by hand")
    fl, fm, ol, om = (la, ma, lb, mb) if focus == 0 else (lb, mb, la, ma)
    if fm == om:
        return ("unchecked", "the recorded group means are equal")
    if (fm > om) != up:
        g = sorted(gcols or ())
        who = f"{g[0]} = {fl}" if len(g) == 1 and not props else repr(fl)
        if src == "t":
            return ("mismatch", f"claim says {word} in {who}; the recorded t ({(comp.get('result') or {}).get('t')}, "
                                f"group_a = {la}) says it is {'lower' if up else 'higher'}")
        return ("mismatch", f"claim says {word} in {who}; recorded {src} {fl!r} = {fm:g}, {ol!r} = {om:g}")
    return ("ok", "")


# ---------------------------------------------------------------- EXTENSION: explicit bindings (stated.at / stated.compare)
# The text rules above guess which recorded number a sentence means. A binding says it: the claim names the
# place in the cited record ("snf.proportion", "terms.age.or", "c019:proportion") each number was copied from.
_MISSING = object()
_OP_RE = re.compile(r"^\s*(<=|>=|<|>|≤|≥|=|≈|~)?")


def result_paths(res, prefix: str = "", depth: int = 0) -> list:
    """[(path, value)] for every number or text a record's result holds, as `stated.at` addresses them."""
    out = []
    if isinstance(res, dict) and depth < 6:
        for k, v in res.items():
            out += result_paths(v, f"{prefix}.{k}" if prefix else str(k), depth + 1)
    elif isinstance(res, list) and depth < 6:
        for i, v in enumerate(res[:200]):
            out += result_paths(v, f"{prefix}.{i}" if prefix else str(i), depth + 1)
    elif prefix and res is not None and not isinstance(res, (dict, list)):
        out.append((prefix, res))
    return out


def _resolve_path(res, path):
    """The value at a dot path into a result ("terms.discharge_to[snf].or"; a list by index). A key may itself
    hold dots ("C(sex)[T.M]"): every way of splitting the path is tried. _MISSING if no reading or several."""
    if isinstance(path, (list, tuple)):
        node = res
        for part in path:
            if isinstance(node, dict) and str(part) in {str(k) for k in node}:
                node = next(v for k, v in node.items() if str(k) == str(part))
            elif isinstance(node, list) and str(part).isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                return _MISSING
        return node
    if not isinstance(path, str) or not path.strip():
        return _MISSING

    def walk(node, rest, depth=0):
        if depth > 8:
            return []
        hits = []
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if rest == ks:
                    hits.append(v)
                elif rest.startswith(ks + "."):
                    hits += walk(v, rest[len(ks) + 1:], depth + 1)
        elif isinstance(node, list):
            head, _, tail = rest.partition(".")
            if head.isdigit() and int(head) < len(node):
                hits += [node[int(head)]] if not tail else walk(node[int(head)], tail, depth + 1)
        return hits
    hits = walk(res, path.strip())
    return hits[0] if len(hits) == 1 else _MISSING


_NUM_ONLY = re.compile(r"\s*" + _NUM + r"\s*$")
_LABEL_RE = re.compile(r"^\s*[A-Za-z][A-Za-z_\s-]*(?=\s*(?:<=|>=|<|>|≤|≥|=|≈|~))")    # "p < 0.001": the "p"


def _split_ref(ref, comps: dict):
    """(record id or None, path) of a binding target. "<id>:<path>" names another record; the id may itself hold
    a colon ("run:3:proportion"), and a path may ("terms.age:sex.p"): the longest id of the log that leads wins."""
    if isinstance(ref, str) and ":" in ref:
        for rid in sorted(comps, key=len, reverse=True):
            head = ref.lstrip()[:len(rid)]
            if head == rid and ref.lstrip()[len(rid):].lstrip().startswith(":"):
                return rid, ref.lstrip()[len(rid):].lstrip()[1:]
    return None, ref


_EXPR_SEPS = (" - ", " / ")


def _plain_value(ref, cid: str, cited: set, comps: dict):
    """(value, where, problem) for one place: "path" in the cited record, or "id:path" in another record the
    claim cites."""
    rid, path = _split_ref(ref, comps)
    rid = cid if rid is None else rid
    where = f"{rid}:{path}" if rid != cid else str(path)
    if rid not in cited:
        return _MISSING, where, f"binds to {rid!r}, which the claim does not cite"
    c = comps.get(rid)
    if c is None or _is_error(c):
        return _MISSING, where, f"record {rid!r} errored or is not in the log"
    v = _resolve_path(c.get("result"), path)
    if v is _MISSING or isinstance(v, (dict, list)) or v is None:
        return _MISSING, where, f"no single value at {where!r} in the record (list the paths with --paths {rid})"
    if isinstance(v, str) and _NUM_ONLY.match(v) and _finite(_to_float(v)):      # a number the record keeps as text
        v = _to_float(v)
    return v, where, None


def _expr_parts(ref, cid: str, cited: set, comps: dict):
    """The ways to read `ref` as "<place> - <place>" or "<place> / <place>": [(sep, a, b)], each side one place
    that exists. Empty when `ref` is itself a place (a key may hold " - " or " / "), so a place always wins."""
    if not isinstance(ref, str) or _plain_value(ref, cid, cited, comps)[2] is None:
        return []
    out = []
    for sep in _EXPR_SEPS:
        for m in re.finditer(re.escape(sep), ref):
            a, b = ref[:m.start()].strip(), ref[m.end():].strip()
            if a and b and all(_plain_value(x, cid, cited, comps)[2] is None for x in (a, b)):
                out.append((sep, a, b))
    return out


def _ref_ids(ref, comps: dict) -> set:
    """The record ids a binding target names ("c2:proportion - c1:home.proportion": both); None for the cited one."""
    ids = {_split_ref(ref, comps)[0]}
    if isinstance(ref, str):
        for sep in _EXPR_SEPS:
            for m in re.finditer(re.escape(sep), ref):
                ids |= {_split_ref(ref[m.end():], comps)[0]}
    return ids


def _bound_value(ref, cid: str, cited: set, comps: dict):
    """(value, where, problem) for a binding target: a place, or a gap or ratio of two places ("<place> -
    <place>", "<place> / <place>"). Each side is one place: nothing is chained, so "a - b - c" is refused
    rather than read in an order the writer did not mean."""
    plain = _plain_value(ref, cid, cited, comps)
    if plain[2] is None or not isinstance(ref, str) or not any(sep in ref for sep in _EXPR_SEPS):
        return plain
    parts = _expr_parts(ref, cid, cited, comps)
    if len(parts) != 1:
        if not parts:                                       # say which side is missing, when there is one split
            cuts = [(sep, ref[:m.start()].strip(), ref[m.end():].strip()) for sep in _EXPR_SEPS for m in re.finditer(re.escape(sep), ref)]
            if len(cuts) == 1 and all(cuts[0][1:]):
                for x in cuts[0][1:]:
                    v, w, pr = _plain_value(x, cid, cited, comps)
                    if pr:
                        return _MISSING, str(ref), pr
            return _MISSING, str(ref), (f"{ref!r} is neither a place nor a gap or ratio of two places (a number "
                                        "derived from three or more needs its own record)")
        return _MISSING, str(ref), f"{ref!r} can be read as more than one gap or ratio; record the number itself"
    sep, a, b = parts[0]
    (va, wa, _), (vb, wb, _) = (_plain_value(x, cid, cited, comps) for x in (a, b))
    where = f"{wa}{sep}{wb}"
    if not (_finite(va) and _finite(vb)) or (sep == " / " and vb == 0):
        return _MISSING, where, f"{where!r} is not a number"
    return (_fl(va) - _fl(vb) if sep == " - " else _fl(va) / _fl(vb)), where, None


def _fits(written, rec) -> bool:
    """A number as the claim writes it ("19.9%", "<0.001", 2.03, "2.0") against a recorded value: equal to the
    digits it is written with; a percentage against a recorded proportion; a bound against the value. Text
    against text: the same word."""
    if isinstance(rec, bool) or not isinstance(rec, (int, float)):
        return isinstance(written, str) and written.strip().lower() == str(rec).strip().lower()
    if not _finite(rec):
        return False
    w = _LABEL_RE.sub("", str(written)).strip()
    pct = w.endswith("%")
    num = _to_float(w.rstrip("%").strip())
    if num is None or not math.isfinite(num):
        return False
    op = OPS.get(_OP_RE.match(w).group(1) or "=", _OP_RE.match(w).group(1) or "=")
    cands = [rec * 100.0] if pct and abs(rec) <= 1 else [float(rec)]      # a difference of proportions may be negative
    if (not pct and abs(rec) <= 1 and abs(num) > 1) or (pct and abs(rec) > 1):   # "19.9" for a recorded 0.199; "150%" for 1.5
        cands.append(rec * 100.0)
    tol = _half_last_digit(w.rstrip("%").strip())
    for c in cands:
        if op == "=" and abs(c - num) <= tol:
            return True
        if (op == "<" and c < num) or (op == "<=" and c <= num + tol) or (op == ">" and c > num) or (
                op == ">=" and c >= num - tol):
            return True
    return False


def _binding_check(st_raw: dict, cid: str, cited: set, comps: dict):
    """(failures, flags, the numbers the bindings cover). `at`: {place: number as written}. `compare`:
    [[place or number, "<" | ">" | "<=" | ">=" | "=", place or number], ...], the direction the claim states."""
    failures, flags, covered = [], [], []
    at = st_raw.get("at")
    for ref, written in (at.items() if isinstance(at, dict) else ()):
        writtens = written if isinstance(written, list) else [written]
        v, where, problem = _bound_value(ref, cid, cited, comps)
        # d and t take their sign from the order of the two groups: written without a sign, the size is compared
        # (the statistic itself, at the top of its record: "means.d" is the mean of a group named d, "terms.x.t"
        # a coefficient's t, "a:d - b:d" a gap, and each of those has a sign of its own)
        signless = isinstance(ref, str) and str(_split_ref(ref, comps)[1]).strip() in ("d", "t") \
            and isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0
        rec_v = v
        for w in writtens:
            v = rec_v
            if signless and isinstance(w, (str, int, float)) and not isinstance(w, bool) \
                    and not re.match(r"\s*(?:[<>=≤≥≈~]+\s*)?[-−]", str(w)):
                v = abs(rec_v)
                if not st_raw.get("compare") and not any(f.startswith("SIZE_ONLY") for f in flags):
                    flags.append(f"SIZE_ONLY: {ref} is written without a sign, so only its size was compared; "
                                 "give the direction under stated.compare")
            n = _to_float(str(w).strip().rstrip("%")) if not isinstance(w, bool) else None
            if n is not None:
                covered.append(n)
            if problem:
                failures.append(("VALUE_MISMATCH", f"stated {w!r}: {problem}"))
            elif not _fits(w, v):
                shown = f"{v:.6g}" if isinstance(v, float) else str(v)
                failures.append(("VALUE_MISMATCH", f"stated {w!r} at {where}; the record holds {shown}"))
    cmp_ = st_raw.get("compare")
    for row in (cmp_ if isinstance(cmp_, list) else ()):
        if not (isinstance(row, (list, tuple)) and len(row) == 3):
            continue
        vals, bad = [], None
        for side in (row[0], row[2]):
            if isinstance(side, (int, float)) and not isinstance(side, bool):
                if not _finite(side):
                    bad = f"{side!r} is not a finite number"
                    break
                vals.append(_fl(side))
                continue
            v, where, problem = _bound_value(side, cid, cited, comps)
            if problem and isinstance(side, str) and _NUM_ONLY.match(side) and _finite(_to_float(side)):
                vals.append(_to_float(side))                   # "0.05": a number written as text, no place
                continue
            if problem or isinstance(v, bool) or not isinstance(v, (int, float)) or not _finite(v):
                bad = problem or f"{where!r} is not a number"
                break
            vals.append(_fl(v))
        op = OPS.get(str(row[1]).strip(), str(row[1]).strip())
        if bad:
            failures.append(("VALUE_MISMATCH", f"compare {row[0]!r} {row[1]} {row[2]!r}: {bad}"))
        elif op not in ("<", ">", "<=", ">=", "="):
            failures.append(("VALUE_MISMATCH", f"compare {row!r}: unknown operator {row[1]!r}"))
        elif not {"<": vals[0] < vals[1], ">": vals[0] > vals[1], "<=": vals[0] <= vals[1],
                  ">=": vals[0] >= vals[1], "=": vals[0] == vals[1]}[op]:
            failures.append(("SIGN_MISMATCH", f"claim states {row[0]} {op} {row[2]}; the record holds "
                             f"{vals[0]:.6g} and {vals[1]:.6g}"))
    return failures, flags, covered


def _unbound_numbers(text: str, mask: list, covered: list) -> list:
    """The numbers a claim writes that nothing compared with the record: not bound under `stated.at`, not a
    statistic the rules read, not part of a name the ledger knows (`mask`: column names, aliases, ids)."""
    t = text
    for ph in sorted({m for m in mask if isinstance(m, str) and m.strip() and not _NUM_ONLY.match(m)}, key=len, reverse=True):
        rx = _name_rx(ph, plural=False)                       # (a name that is itself a number, an integer id, hides nothing)
        if rx is not None:                                    # "col = 1" too: a level, never a number with decimals
            t = re.sub(rx.pattern + r"(?:\s*==?\s*\d+(?![0-9A-Za-z_%]|[.,]\d))?", lambda m: " " * len(m.group()), t, flags=re.I)
    out = []
    for m in _TEXT_NUM.finditer(t):
        v = _to_float(m.group())
        if v is None or any(abs(v - c) <= 1e-12 + 1e-9 * abs(c) for c in covered):
            continue
        if _CI_LEVEL.match(t, m.end()):                       # "95% CI": the level of an interval, no finding
            continue
        out.append(m.group() + ("%" if t[m.end():m.end() + 1] == "%" else ""))
    return out


_CI_LEVEL = re.compile(r"\s*%[\s-]*(?:CI\b|C\.I|conf|credible|prediction|interval)", re.I)


def audit_claim(claim: dict, ledger: dict, comps: dict, strict: bool = False) -> dict:
    """Paper rules by default. strict=True (EXTENSION) also fails: wrong sign of a stated r, "higher"/"lower"
    against the recorded means of a two-group test, stated
    t/F/chi2/d off from the record, and a claim about one group citing a computation that grouped by
    something else, or a directional claim about a group citing a multi-level omnibus test. Strict failures
    use their own class names so they never pass as the paper's classes."""
    out = {"id": claim.get("id"), "text": claim.get("text") or "", "cites": claim.get("cites"),
           "verdict": None, "reason": "", "also": [], "flags": []}
    failures: list[tuple[str, str]] = []
    cols = list(ledger.get("columns", []))
    groups = list(ledger.get("group_columns", []))
    derived = ledger.get("derived", {}) or {}
    canon = {c.lower(): c for c in cols + groups + list(derived)}

    def finish():
        if failures:
            out["verdict"], out["reason"] = failures[0]
            out["also"] = [f"{k}: {r}" for k, r in failures[1:]]
        else:
            out["verdict"] = "CLEAN"
            out["reason"] = "no implemented rule found a defect (screening result, not a certificate)"
        return out

    cid = claim.get("cites")
    st_raw = claim.get("stated") if isinstance(claim.get("stated"), dict) else {}
    if isinstance(claim.get("context"), list) and "context" not in st_raw:     # written beside `stated`: same meaning
        st_raw = dict(st_raw, context=claim["context"])
    cited = {str(x) for x in (cid if isinstance(cid, (list, tuple)) else [cid]) if x not in (None, "")}
    if isinstance(cid, (list, tuple)):          # several ids: audit against the first, say so
        bound_ids = {i for r in st_raw["at"] for i in _ref_ids(r, comps)} if isinstance(st_raw.get("at"), dict) else set()
        if len(cid) > 1 and not {str(x) for x in cid[1:]} <= bound_ids:
            out["flags"].append(f"MULTIPLE_CITATIONS: the rules were run against {cid[0]!r} only; bind the numbers "
                                "taken from the other ids under stated.at (\"<id>:<path>\"), or make one claim per id")
        cid = cid[0] if cid else None
    cid = None if cid is None or cid == "" else str(cid)     # a log may use integer ids
    comp = comps.get(cid) if cid else None
    if comp is None:
        failures.append(("MISSING", "cites no computation" if not cid else f"cited id {cid!r} is not in the log"))
        return finish()
    if _is_error(comp):
        failures.append(("ERRORED", f"cited computation errored or returned nothing ({comp.get('error')!r})"))
        return finish()

    args = _args(comp)
    test = (comp.get("test") or comp.get("tool") or "").lower()
    used_direct = {canon.get(str(v).lower(), str(v)) for v in computation_variables(comp)}
    used_first, others = set(used_direct), []
    if strict and isinstance(st_raw.get("at"), dict):      # a second cited record a number is bound to: its columns too
        for rid in sorted({i for r in st_raw["at"] for i in _ref_ids(r, comps)} & cited - {cid, None}):
            if rid in comps and not _is_error(comps[rid]):
                others.append(rid)
                used_direct |= {canon.get(str(v).lower(), str(v)) for v in computation_variables(comps[rid])}
    used_all = set(used_direct)
    # EXTENSION: a derived feature counts as using its source columns
    used_all |= {s for v in list(used_all) for s in derived.get(v, [])}
    used = used_all - set(groups)
    text = out["text"]
    all_named = resolve_columns(text, cols + list(derived) + groups, ledger, out["flags"], no_plural=set(groups))
    if ledger.get("not_columns"):                    # what the claim would name without the `not_columns` mask
        unmasked = resolve_columns(text, cols + list(derived) + groups, {k: v for k, v in ledger.items() if k != "not_columns"},
                                   [], no_plural=set(groups))
        if unmasked != all_named:
            out["flags"].append(f"NOT_COLUMNS_APPLIED: without `not_columns` this claim names {sorted(unmasked)}, with it "
                                f"{sorted(all_named)}; check that the masked phrase names no column here")
    la0 = ledger.get("level_aliases")
    if isinstance(la0, dict) and la0:                       # "sent home" names discharge_to as "discharge_to = home" would
        # not inside a phrase the ledger reads otherwise: a `not_columns` phrase, a column's alias ("home visits")
        t0 = text
        taken = [x for x in (ledger.get("not_columns") if isinstance(ledger.get("not_columns"), list) else [])] + [
            ph for v in (ledger.get("aliases") or {}).values() for ph in ([v] if isinstance(v, str) else v if isinstance(v, (list, tuple)) else [])]
        for ph in sorted((x for x in taken if isinstance(x, str) and x.strip()), key=len, reverse=True):
            t0 = re.sub(r"(?<![0-9A-Za-z_])" + r"\s+".join(map(re.escape, ph.split())) + r"(?![0-9A-Za-z_])", " ; ", t0, flags=re.I)
        said0: list = []
        apply_level_aliases(t0, {"level_aliases": la0}, said0)
        all_named = set(all_named) | {canon.get(str(c).lower(), str(c)) for c, _ in said0}
    named = all_named - set(groups)
    named_groups = all_named & set(groups)
    if not used and named:
        # the bundle scanner counts every column/col_a/col_b/value_column of the row as a subject, group
        # columns included; a row about group columns only therefore fails a claim about anything else
        gcols = {canon.get(str(args[k]).lower(), str(args[k])) for k in ("group_column", "by", "groupby")
                 if isinstance(args.get(k), str)}
        used = (used_all & set(groups)) - gcols

    # VARIABLE rule: engages only if the claim resolves a column and the row has a subject column
    if not named and named_groups and used_all and not used_all - set(groups):
        # EXTENSION: label vs label (e.g. a Fisher test of HDF by Type): check the label columns themselves
        if not named_groups <= used_all:
            failures.append(("VARIABLE_MISMATCH", f"claim names {sorted(named_groups)}; cited computation used "
                             f"{sorted(used_all)}; not used: {sorted(named_groups - used_all)}"))
    elif not named:
        out["flags"].append("VARIABLE_CHECK_DISENGAGED: the claim names no dataset column; its variables were "
                            "not checked (unchecked, not passed)")
    elif not used:
        out["flags"].append("VARIABLE_CHECK_DISENGAGED: the cited computation records no subject column")
    else:
        names_ok = {n for n in named if n in used or (derived.get(n) and set(derived[n]) <= used)}
        if names_ok != named:
            failures.append(("VARIABLE_MISMATCH", f"claim names {sorted(named)}; cited computation used "
                             f"{sorted(used)}; not used: {sorted(named - names_ok)}"))
        elif others:                                        # the rules read the first record: it must be about the claim
            first = (used_first | {s for v in used_first for s in derived.get(v, [])}) - set(groups)
            in_first = {n for n in named if n in first or (derived.get(n) and set(derived[n]) <= first)}
            if first and not in_first:
                failures.append(("VARIABLE_MISMATCH", f"claim names {sorted(named)}; the first cited computation "
                                 f"{cid!r}, which the rules read, used {sorted(first)}; a number bound in {others} "
                                 "does not make it a computation about them"))
            elif first and in_first != named:
                out["flags"].append(f"VARIABLES_FROM_OTHER_RECORD: {sorted(named - in_first)} are used by {others}, not by "
                                    f"{cid!r}; the statistics the rules read come from {cid!r}: check that the "
                                    f"sentence does not state them for {sorted(named - in_first)}")
        via_derived = {s for v in used_direct for s in derived.get(v, [])} - used_direct
        for n in sorted(named & via_derived):
            dv = sorted(v for v in used_direct if n in derived.get(v, []))
            out["flags"].append(f"DERIVED_NOT_SOURCE: the claim names source column {n!r}; the cited computation "
                                f"used the derived feature {dv} (built from it), not {n!r} itself")

    st = parse_stated(claim)
    la_all = ledger.get("level_aliases")
    la_all = {c: v for c, v in la_all.items() if str(c).lower() in {str(x).lower() for x in computation_variables(comp)}} \
        if isinstance(la_all, dict) else {}
    said: list = []                                 # the (column, value) pairs the claim names through a value alias
    text_la = apply_level_aliases(text, {"level_aliases": la_all}, said) if la_all else text
    levels = {c: {str(lv) for c2, lv in said if c2 == c} for c, _ in said}
    rec = recorded_stats(comp, set(all_named) | set(levels), text_la, levels)
    unclear_term = rec.pop("_terms", None) == "unclear"
    if strict and isinstance(st_raw.get("at"), dict):      # a statistic bound to a place of the same name is read there
        want = {k: st.get(k) for k in STAT_KEYS + ("d", "or") if st.get(k) is not None}
        if st.get("effect_size") is not None:
            want.setdefault("r", st["effect_size"])
        for ref, w in st_raw["at"].items():
            k = _norm_key(str(ref).replace(":", ".").rsplit(".", 1)[-1])
            n = _to_float(str(w).strip().rstrip("%")) if isinstance(w, (str, int, float)) and not isinstance(w, bool) else None
            if k in want and n is not None and abs(abs(n) - abs(want[k])) <= 1e-12:
                v = _plain_value(ref, cid, cited, comps)[0]     # one place only: a gap of two p values is no p
                if v is not _MISSING and _finite(v):
                    if _finite(rec.get(k)) and abs(rec[k] - v) > 1e-9 * max(1.0, abs(v)):
                        out["flags"].append(f"STAT_PLACE_DIFFERS: read from the words, this claim's {k} is {rec[k]:.6g} in "
                                            f"{cid!r}; the binding reads {float(v):.6g} at {ref!r} and was used: "
                                            "check that the place is the one the sentence means")
                    rec[k] = float(v)
                    want.pop(k)
        unclear_term = unclear_term and bool(want)
    cp, op = st.get("p"), st.get("p_op", "=")
    if op == "=" and cp == 0:                     # EXTENSION: "p = 0.0000" is printed output, read it as p < 0.001
        op, cp = "<", 0.001
    es = st.get("effect_size", st.get("r"))       # the paper's artifact field "effect_size" (r-type)
    r_signed = st.get("r")                        # EXTENSION: only a stated r / rho carries a sign
    d = st.get("d")
    claims_stat = cp is not None or es is not None or d is not None
    row_has_stat = any(k in rec for k in STAT_KEYS)

    if (claims_stat or st.get("or") is not None) and unclear_term:
        out["flags"].append("STAT_TERM_UNCLEAR: the cited model records several terms and the claim does not single "
                            "one out (name its column, and the level for a category); its numbers were not checked")
    elif claims_stat and not row_has_stat:
        failures.append(("STAT_UNVERIFIABLE", "claim states a test statistic; the cited computation records none"))
    else:
        if cp is not None and "p" in rec:
            why = _p_value_mismatch(cp, rec["p"]) if op == "=" else _p_ineq_mismatch(cp, op, rec["p"])
            if why:
                failures.append(("STAT_MISMATCH", f"p: {why}"))
        if es is not None and "r" in rec and abs(abs(es) - abs(rec["r"])) > R_TOL:
            failures.append(("STAT_MISMATCH", f"stated |effect| {abs(es)} vs recorded |r| {abs(rec['r'])} "
                             f"(tolerance {R_TOL})"))

    used_groups = (used_all & set(groups)) | _label_groups(args, groups)
    omni = test in OMNIBUS or bool(args.get("omnibus"))
    gcols = set(used_groups) | {canon.get(str(args[k]).lower(), str(args[k])) for k in ("group_column", "by", "groupby")
                                if isinstance(args.get(k), str)}
    la = ledger.get("level_aliases")                 # only of the columns the cited computation used
    la = {c: v for c, v in la.items() if c in used_all | gcols} if isinstance(la, dict) else {}
    gcols |= set(la)                                 # a column whose values the ledger names is a grouping
    sdir = (claim.get("stated") or {}).get("direction")
    dcheck = _direction_check(apply_level_aliases(text, {"level_aliases": la}), comp, gcols or named_groups, sdir.lower().strip() if isinstance(sdir, str) else None,
                              ledger, grouped=bool(gcols))
    if strict:
        if r_signed is not None and "r" in rec and r_signed * rec["r"] < 0:
            failures.append(("SIGN_MISMATCH", f"stated {r_signed}, recorded r = {rec['r']}"))
        if dcheck and dcheck[0] == "mismatch":
            failures.append(("SIGN_MISMATCH", dcheck[1]))
        if st.get("or") is not None and isinstance(rec.get("or"), float) and abs(st["or"] - rec["or"]) > st["or_tol"]:
            inv = rec["or"] > 0 and st["or"] > 0 and abs(st["or"] - 1 / rec["or"]) <= st["or_tol"]
            failures.append(("STAT_MISMATCH_EXT", f"stated odds ratio {st['or']}, recorded {rec['or']:.4g}" + (
                " (the stated value is 1 / the recorded one: the other level or direction; record that odds ratio "
                "and cite it)" if inv else "")))
        b_fail, b_flags, covered = _binding_check(st_raw, cid, cited, comps)
        failures += b_fail
        in_text = [x for x in (_to_float(m.group()) for m in _TEXT_NUM.finditer(text)) if x is not None]
        absent = [c for c in covered if not any(abs(c - x) <= 1e-9 * max(1.0, abs(c)) for x in in_text)]
        if absent:                                          # a binding checks a number the sentence writes
            b_flags.append("BOUND_NOT_IN_TEXT: stated.at binds " + ", ".join(f"{c:g}" for c in absent[:8]) + ", which "
                           "the claim does not write as a number; bind the numbers the sentence states")
        cmp_rows = st_raw.get("compare") if isinstance(st_raw.get("compare"), list) else []
        # below the smallest usual level the outcome is the same at every level: nothing to state
        if (_Q_RE.search(text) or (cp is not None and isinstance(rec.get("p"), (int, float)) and rec["p"] >= min(ALPHAS))) and not any(
                isinstance(s, str) and {"p", "q"} & set(re.split(r"[.:\s]+", s)) for r in cmp_rows
                if isinstance(r, (list, tuple)) for s in r):
            b_flags.append("OUTCOME_NOT_COMPARED: the claim writes a q, or a p of 0.01 or more; whether its words call that result "
                           "significant, or not, was not read. State it under stated.compare, as "
                           '[["p", "<", 0.05]] or [["p", ">=", 0.05]]')
        # the comparisons say "below the level" or "not below it"; the sentence either holds a negation or not.
        # When every such comparison says one thing and the sentence reads the other way, a person should look.
        senses = set()
        for r in cmp_rows:
            if not (isinstance(r, (list, tuple)) and len(r) == 3):
                continue
            on_p = [isinstance(s, str) and bool({"p", "q"} & set(re.split(r"[.:\s]+", s))) for s in (r[0], r[2])]
            o = OPS.get(str(r[1]).strip(), str(r[1]).strip())
            if on_p[0] != on_p[1] and o in ("<", "<=", ">", ">="):
                senses.add((o in ("<", "<=")) == on_p[0])                  # True: the p or q is below the level
        rp = rec.get("p")
        if not senses and isinstance(rp, (int, float)) and not isinstance(rp, bool) and _finite(rp) \
                and (rp < min(ALPHAS) or rp >= max(ALPHAS)) and (rp < min(ALPHAS)) == bool(_NEG.search(_strip_bounds(text))):
            # no comparison given: the record's own p, when it is clear of both usual levels, against the sentence
            b_flags.append(f"OUTCOME_WORDING: the cited record's p is {rp:.3g} and the sentence "
                           + ("holds a" if rp < min(ALPHAS) else "holds no") + " negation; read the sentence against "
                           "the record, and state the outcome under stated.compare")
        if len(senses) == 1 and next(iter(senses)) == bool(_NEG.search(_strip_bounds(text))):
            b_flags.append("OUTCOME_WORDING: stated.compare puts the p or q " + ("below" if True in senses else "at or above")
                           + " the level, and the sentence " + ("holds" if True in senses else "holds no")
                           + " negation; read the sentence against the comparison")
        out["flags"] += b_flags
        sq = st_raw.get("q")                                # a q given only as a field is compared like a written one
        q_text = text if _Q_RE.search(text) or not _finite(_to_float(sq)) else f"{text} (q = {str(sq).lstrip('=<>≤≥≈~ ')})"
        q_fail, q_flags = _q_check(q_text, comp, all_named, comps, set(groups))
        if q_fail:
            failures.append(("STAT_MISMATCH_EXT", q_fail))
        out["flags"] += q_flags
        rc_fail, rc_flags = _rate_count_check(text, comp, covered)
        if rc_fail:
            failures.append(rc_fail)
        out["flags"] += rc_flags
        read = [st[k] for k in ("p", "r", "effect_size", "t", "F", "chi2", "d", "or") if st.get(k) is not None
                and (k in rec or (k == "effect_size" and "r" in rec))]
        qm = _Q_RE.search(text)
        if qm and isinstance(comp.get("result"), dict) and comp["result"].get("q") is not None:
            read.append(_to_float(qm.group(2)))
        mask = cols + groups + list(derived) + [str(k) for k in comps] + [
            ph for v in (ledger.get("aliases") or {}).values() for ph in ([v] if isinstance(v, str) else v if isinstance(v, (list, tuple)) else [])] + [
            ph for lv in (ledger.get("level_aliases") or {}).values() if isinstance(lv, dict)
            for v in lv.values() for ph in ([v] if isinstance(v, str) else v if isinstance(v, list) else [])]
        ctx = [w for w in (st_raw.get("context") if isinstance(st_raw.get("context"), list) else [])
               if isinstance(w, (str, int, float)) and not isinstance(w, bool)]
        ctx_n = [n for n in (_to_float(str(w).strip().rstrip("%")) for w in ctx) if n is not None]
        unbound = _unbound_numbers(text, mask, covered + ctx_n + [x for x in read if x is not None])
        out["bound"], out["unbound"], out["context"] = len(covered), unbound, [str(w) for w in ctx]
        cmp_rows = [r for r in (st_raw.get("compare") if isinstance(st_raw.get("compare"), list) else [])
                    if isinstance(r, (list, tuple)) and len(r) == 3]
        if cmp_rows and dcheck and dcheck[0] == "unchecked" and not any(k == "SIGN_MISMATCH" for k, _ in b_fail):
            dcheck = ("bound", "; ".join(f"{a} {o} {b}" for a, o, b in cmp_rows))
        if unbound:
            places = [(p_, v) for p_, v in result_paths(comp.get("result")) if _finite(v)]

            def hint(u):                                    # where the cited record holds a value the number fits
                fit = [p_ for p_, v in places if _fits(u, v)]
                return f"{u} (fits {', '.join(fit[:3])}{' ...' if len(fit) > 3 else ''})" if fit else f"{u} (fits no value in {cid})"
            out["flags"].append("UNBOUND_NUMBERS: " + ", ".join(hint(u) for u in unbound[:12]) + (" ..." if len(unbound) > 12 else "")
                                + " in this claim were not compared with any record; bind each under stated.at "
                                "(\"<path>\": \"<number as written>\"; list a record's paths with --paths <id>)")
        for key in ("t", "F", "chi2", "d"):
            if st.get(key) is not None and key in rec and _rel_off(st[key], rec[key]):
                failures.append(("STAT_MISMATCH_EXT", f"stated {key} = {st[key]}, recorded {rec[key]}"))
        # a statistic written with "=" is a copy of the record: it must match to the digits it is written with
        failed = " ".join(r for _, r in failures)
        for key, rxs in (("p", (P_RE,)), ("r", (R_RE,)), ("t", (_T_RE,)), ("F", (_F_RE,)), ("chi2", (CHI_RE,)),
                         ("d", (_D_COHEN_RE, _D_BARE_RE))):
            if st.get(key) is None or not _finite(rec.get(key)) or rec[key] == 0 or (key == "p" and op != "="):
                continue                                    # a recorded 0 is a printed "0.0000", itself rounded; a
                # p that `stated` gives as a bound is a bound, whatever the words say
            # the mention the rules read: written with "=", and the number they took (`stated` overrides the words)
            m = next((m for rx in rxs for m in rx.finditer(text) if m.group(1) == "=" and (n := _to_float(m.group(2))) is not None
                      and n != 0 and abs(abs(n) - abs(st[key])) <= 1e-12 * max(1.0, abs(n))), None)
            if m is None:
                continue
            w, num = m.group(2), _to_float(m.group(2))
            if abs(abs(num) - abs(rec[key])) > _half_last_digit(w, 0.0) + 1e-9 * max(abs(num), abs(rec[key])) \
                    and f"stated {key} = " not in failed and not (key == "p" and "p: " in failed):
                failures.append(("STAT_MISMATCH_EXT", f"stated {key} = {w}; the record holds {rec[key]:.6g}, which "
                                 "does not round to it"))
        if named_groups:
            if not named_groups <= used_groups:
                failures.append(("GROUP_MISMATCH", f"claim is about {sorted(named_groups)}, the computation "
                                 f"grouped by {sorted(used_groups) or 'nothing recorded'}"))
            elif omni:
                multi = _levels(comp)
                if multi is not False and _directional(text, _record_quantities(st_raw, cid, comps)):     # more than two levels, or not recorded
                    failures.append(("GROUP_MISMATCH", "directional claim about a specific group cites an omnibus "
                                     "test that does not record a two-group contrast"))
                elif multi is None:
                    out["flags"].append("OMNIBUS_GROUP_UNCHECKED: an omnibus test is cited for a claim about a group "
                                        "and its number of levels is not recorded; check the contrast")
        elif omni and _directional(text, _record_quantities(st_raw, cid, comps)) and _levels(comp) is not False:
            failures.append(("GROUP_MISMATCH", "comparative claim cites an omnibus test; the record does not show a "
                             "two-group contrast"))

    # advisory flags: the paper's documented blind spots (EXTENSION)
    if cp is not None and "p" not in rec:
        out["flags"].append("QUANTITY_NOT_RECORDED: the claim states a p the cited computation does not record")
    if es is not None and "r" not in rec:
        out["flags"].append(f"QUANTITY_NOT_RECORDED: the claim states an effect size; the cited {test or 'test'} "
                            "records no r, so it was not checked")
    if st.get("or") is not None and "or" not in rec and not unclear_term:
        out["flags"].append(f"QUANTITY_NOT_RECORDED: the claim states an odds ratio; the cited {test or 'test'} "
                            "records none the script can read (a number under \"or\" or \"odds_ratio\"), so it "
                            "was not checked")
    if st.get("or_unread"):
        out["flags"].append("ODDS_RATIO_NOT_READ: the claim mentions an odds ratio the script could not read from the "
                            "text, so it was not checked; give it as \"or\" in `stated`")
    if d is not None and "d" not in rec:
        out["flags"].append(f"QUANTITY_NOT_RECORDED: the claim states Cohen's d; the cited {test or 'test'} "
                            "records none, so it was not checked")
    if d is not None and "d" in rec and abs(abs(d) - abs(rec["d"])) > 0.05:
        out["flags"].append(f"D_DIFFERS: stated d = {d}, recorded d = {rec['d']}")
    if r_signed is not None and "r" in rec and r_signed * rec["r"] < 0:
        out["flags"].append(f"SIGN_DIFFERS: stated {r_signed}, recorded r = {rec['r']}")
    elif r_signed is None and "r" in rec and rec["r"] != 0 and (es is None or es > 0):   # words only: no stated r
        tb = _strip_bounds(text)
        upw = re.findall(r"\b(?:increase[sd]?|increasing|higher|more|raises?|rises?|positive(?:ly)?)\b", tb, re.I)
        downw = re.findall(r"\b(?:decrease[sd]?|decreasing|lower|less|fewer|reduces?|falls?|negative(?:ly)?|"
                           r"inverse(?:ly)?)\b", tb, re.I)
        # "lower X goes with lower Y" states a positive relation, so only a single "down" word contradicts r > 0
        if (rec["r"] < 0 and upw and not downw) or (rec["r"] > 0 and len(downw) == 1 and not upw):
            out["flags"].append(f"DIRECTION_CHECK: recorded r = {rec['r']:.3g}; the claim's words state the opposite "
                                "direction")
    warn = comp["result"].get("warning") if isinstance(comp.get("result"), dict) else None
    if isinstance(warn, str) and warn:                # e.g. ledger.py: chi-square with an expected count below 5
        out["flags"].append(f"RECORD_WARNING: the cited record carries a warning: {warn}")
    if dcheck and dcheck[0] == "mismatch":
        out["flags"].append(f"DIRECTION_DIFFERS: {dcheck[1]}")
    elif dcheck and dcheck[0] == "bound":
        out["flags"].append(f"DIRECTION_BOUND: the words were not read; the direction was checked as stated.compare "
                            f"gives it ({dcheck[1]}); confirm that is what the sentence says")
    elif dcheck and dcheck[0] == "unchecked":
        out["flags"].append(f"DIRECTION_UNCHECKED: {dcheck[1]}" + ("; state it under stated.compare ([\"<path of "
                            "the larger>\", \">\", \"<path of the smaller>\"])" if strict else ""))
    st_test = (st.get("test") or "").lower()
    if st_test and test and not _same_test(st_test, test):
        out["flags"].append(f"TEST_NAME_DIFFERS: claim says {st_test!r}, computation ran {test!r}")
    if op == "=" and cp is not None and "p" in rec and any(
            abs(cp - a) < 0.001 or abs(rec["p"] - a) < 0.001 for a in ALPHAS):
        out["flags"].append("P_AT_ALPHA_BOUNDARY: p within 0.001 of 0.05 or 0.01; check unrounded values")
    if named_groups:
        if not named_groups <= used_groups:
            out["flags"].append(f"COMPARISON_GROUP_DIFFERS: claim is about {sorted(named_groups)}, the computation "
                                f"grouped by {sorted(used_groups) or 'nothing recorded'}")
        elif omni:
            out["flags"].append("COMPARISON_GROUP: an omnibus test is cited for a claim about a specific group; "
                                "check that it tests that contrast")
    if not strict and (st_raw.get("at") or st_raw.get("compare")):
        out["flags"].append("BINDINGS_NOT_CHECKED: stated.at / stated.compare are checked in strict mode only; "
                            "run with --strict")
    return finish()


def index_computations(ledger: dict):
    """{str(id): computation} and the set of ids that occur more than once (the last row wins)."""
    comps, dup = {}, set()
    for c in ledger.get("computations", []):
        if c.get("id") is None:
            continue
        k = str(c["id"])
        if k in comps:
            dup.add(k)
        comps[k] = c
    return comps, dup


def alias_problems(ledger: dict) -> list[str]:
    """Aliases the audit cannot trust: a key that is no column, an empty or non-text phrase, a phrase given to
    two columns, a phrase that reads as a column's own name (that column's or another's)."""
    cols = [str(c) for k in ("columns", "derived", "group_columns", "id_columns") for c in (ledger.get(k) or ())]
    toks = {c: _column_content_tokens(c, keep_index_tokens=True) for c in cols}
    owner: dict[str, str] = {}
    out = []
    for col, phrases in (ledger.get("aliases") or {}).items():
        if col not in cols:
            out.append(f"alias key {col!r} is not a column")
        if not isinstance(phrases, (str, list, tuple)):
            out.append(f"aliases for {col!r} must be a phrase or a list of phrases, not {phrases!r}")
            continue
        for ph in [phrases] if isinstance(phrases, str) else phrases:
            key = " ".join(str(ph).lower().split()) if isinstance(ph, str) else ""
            if not key:
                out.append(f"alias {ph!r} for {col!r} is empty or not text")
                continue
            pt = _column_content_tokens(key, keep_index_tokens=True)
            # its own name is harmless (names match in any case) unless it would lift the common-word guard
            named = [c for c in cols if (c.lower() == key and (c != col or key in COMMON_WORD_COLUMNS))
                     or (c != col and pt and toks[c] == pt)]
            if named:
                out.append(f"alias {ph!r} for {col!r} reads as the name of column {named[0]!r}")
            if owner.setdefault(key, col) != col:
                out.append(f"alias {ph!r} is given to both {owner[key]!r} and {col!r}")
    nc = ledger.get("not_columns") or []
    if not isinstance(nc, list):
        out.append(f"not_columns must be a list of phrases, not {nc!r}")
        nc = []
    names = {c.lower() for c in cols}
    for ph in nc:
        key = " ".join(ph.lower().split()) if isinstance(ph, str) else ""
        if not key:
            out.append(f"not_columns phrase {ph!r} is empty or not text")
        elif key in names:
            out.append(f"not_columns phrase {ph!r} is a column's own name")
        elif key in owner:
            out.append(f"phrase {ph!r} is both an alias of {owner[key]!r} and in not_columns")
    seen: dict[str, str] = {}
    la = ledger.get("level_aliases") or {}
    if not isinstance(la, dict):
        out.append(f"level_aliases must map each column to its values and their phrases, not {la!r}")
        la = {}
    for col, lvs in la.items():
        if col not in cols:
            out.append(f"level_aliases key {col!r} is not a column")
        if not isinstance(lvs, dict):
            out.append(f"level_aliases for {col!r} must map each value to phrases, not {lvs!r}")
            continue
        for lv, phs in lvs.items():
            for ph in [phs] if isinstance(phs, str) else phs if isinstance(phs, list) else [None]:
                key = " ".join(ph.lower().split()) if isinstance(ph, str) else ""
                if not key:
                    out.append(f"level alias {ph!r} for {col} = {lv} is empty or not text")
                elif seen.setdefault(key, f"{col} = {lv}") != f"{col} = {lv}":
                    out.append(f"level alias {ph!r} is given to both {seen[key]} and {col} = {lv}")
    return out


_NUM_TOKEN = re.compile(r"(?<![0-9A-Za-z_.])[-−]?\d+(?:[.,]\d+)*%?")


def uncovered_numbers(report_text: str, claims) -> list[tuple[int, str]]:
    """EXTENSION. Lines of a write-up holding a number that no claim text contains: those numbers were never
    audited. Returns [(line number, number)]."""
    if isinstance(claims, dict):
        claims = claims.get("claims", [])
    norm = lambda x: x.replace("−", "-").replace(",", "").rstrip("%")
    have = {norm(m.group()) for c in claims for m in _NUM_TOKEN.finditer(str(c.get("text") or ""))}
    return [(i, m.group()) for i, line in enumerate(report_text.splitlines(), 1)
            for m in _NUM_TOKEN.finditer(line) if norm(m.group()) not in have
            and not (not line[:m.start()].strip() and line[m.end():m.end() + 2] in (". ", ") "))]   # "1. " list marker


def report_problems(report_text: str, claims, comps) -> dict:
    """EXTENSION. {claim id: [flags]}: a claim whose text is not in the write-up word for word, and a claim whose
    cited id the write-up does not give in the paragraph(s) the claim's text stands in (nor in the text itself).
    Spacing, case and emphasis marks (* _ `) are ignored, and so is the punctuation a clause ends with."""
    if isinstance(claims, dict):
        claims = claims.get("claims", [])
    if not isinstance(report_text, str) or not isinstance(claims, (list, tuple)):
        return {}
    sq = lambda t: " ".join(re.sub(r"[*_`]+", "", t).split()).lower()         # noqa: E731  emphasis marks, spacing
    paras, spans, pos = [], [], 0
    for b in re.split(r"\n\s*\n|\n(?=\s*(?:[-*#|]|\d+[.)]))", report_text):
        b = sq(b)
        if b:
            paras.append(b)
            spans.append((pos, pos + len(b)))
            pos += len(b) + 1
    doc = " ".join(paras)                                   # the text is searched here: a wrapped line that starts
    # with "*p*" or "-0.3" splits a paragraph above, and must not hide a sentence that runs over the break
    out = {}
    for c in claims:
        if not isinstance(c, dict) or not c.get("supported", True):
            continue
        text, flags = sq(str(c.get("text") or "")).rstrip(" .,;:"), []
        cid = c.get("cites")
        cid = cid[0] if isinstance(cid, (list, tuple)) and cid else cid
        at, hit = [], set()
        if text:
            i = doc.find(text)
            while i >= 0:
                at.append(i)
                i = doc.find(text, i + 1)
            hit = {k for i in at for k, (s0, s1) in enumerate(spans) if s0 < i + len(text) and i < s1}
        if text and not at:
            flags.append("CLAIM_TEXT_NOT_IN_REPORT: this text is not in the write-up word for word; the audit is of "
                         "the claims file, so copy the sentence exactly")
        elif at and isinstance(cid, (str, int)) and not isinstance(cid, bool) and str(cid) in comps and sq(str(cid)):
            rx = re.compile(r"(?<![0-9a-z])" + re.escape(sq(str(cid))) + r"(?![0-9a-z])")   # the id as `sq` leaves it
            if not rx.search(text) and not any(rx.search(paras[k]) for k in hit):
                flags.append(f"CITATION_NOT_IN_REPORT: the write-up does not give {cid!r} where this sentence stands; "
                             "if the id is your choice and not the author's, say so (the author cited nothing here)")
        if flags:
            out[str(c.get("id"))] = flags
    return out


def run(ledger: dict, claims, strict: bool = False) -> dict:
    if isinstance(claims, dict):
        claims = claims.get("claims", [])
    comps, dup = index_computations(ledger)
    supported = [c for c in claims if c.get("supported", True)]
    rows = [audit_claim(c, ledger, comps, strict=strict) for c in supported]
    for r in rows:
        cid = r["cites"][0] if isinstance(r["cites"], (list, tuple)) and r["cites"] else r["cites"]
        if cid is not None and str(cid) in dup:
            r["flags"].append(f"DUPLICATE_ID: the log has more than one computation with id {cid!r}; the last one was "
                              "checked")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    return {"mode": "strict" if strict else "paper", "n_claims_total": len(claims), "n_supported": len(supported),
            "n_marked_unsupported": len(claims) - len(supported), "counts": counts,
            "n_disengaged": sum(any(f.startswith("VARIABLE_CHECK_DISENGAGED") for f in r["flags"]) for r in rows),
            "n_flagged_for_human": sum(1 for r in rows if r["flags"]),
            "n_bound": sum(r.get("bound", 0) for r in rows), "n_claims_with_unbound": sum(1 for r in rows if r.get("unbound")),
            "aliases": ledger.get("aliases") or {}, "level_aliases": ledger.get("level_aliases") or {}, "not_columns": ledger.get("not_columns") or [], "alias_problems": alias_problems(ledger), "claims": rows}


def to_markdown(rep: dict) -> str:
    L = ["# Claim-computation binding audit", "",
         f"Supported claims checked: {rep['n_supported']} (marked unsupported: {rep['n_marked_unsupported']}); "
         f"variable check disengaged on {rep['n_disengaged']}.", "",
         "| Verdict | Count |", "|---|---|"]
    L.insert(1, f"Mode: {rep.get('mode', 'paper')} rules" + (" (paper classes plus SIGN_MISMATCH, STAT_MISMATCH_EXT, "
             "VALUE_MISMATCH, GROUP_MISMATCH)" if rep.get("mode") == "strict" else " (the paper's six classes)"))
    for k in ["MISSING", "ERRORED", "VARIABLE_MISMATCH", "STAT_UNVERIFIABLE", "STAT_MISMATCH",
              "SIGN_MISMATCH", "STAT_MISMATCH_EXT", "VALUE_MISMATCH", "GROUP_MISMATCH", "CLEAN"]:
        if k in rep["counts"]:
            L.append(f"| {k} | {rep['counts'][k]} |")

    def cell(xs):
        return "; ".join(xs).replace("|", "\\|") or "-"

    L += ["", "| Claim | Cites | Verdict | Reason | Also failing | Human check needed |", "|---|---|---|---|---|---|"]
    for r in rep["claims"]:
        L.append(f"| {r['id']}: {cell([r['text']])} | {r['cites']} | {r['verdict']} | "
                 f"{cell([r['reason']])} | {cell(r['also'])} | {cell(r['flags'])} |")
    dis = [str(r["id"]) for r in rep["claims"] if any(f.startswith("VARIABLE_CHECK_DISENGAGED") for f in r["flags"])]
    if dis:
        L += ["", f"Variable check did not run on: {', '.join(dis)}. If a claim names a column in everyday words, "
              "that phrase needs an alias."]
    if rep.get("mode") == "strict":
        nb = sum(r.get("bound", 0) for r in rep["claims"])
        ub = [(r["id"], r["unbound"]) for r in rep["claims"] if r.get("unbound")]
        L += ["", f"Numbers bound to a place in a record (stated.at): {nb}. Claims holding a number nothing compared "
              f"with a record: {len(ub)}" + (" (" + "; ".join(f"{i}: {', '.join(u[:6])}" for i, u in ub[:40]) + ")"
                                             if ub else "") + "."]
        cx = [(r["id"], r["context"]) for r in rep["claims"] if r.get("context")]
        if cx:
            L += ["", "Numbers declared as context, not results (check each one): "
                  + "; ".join(f"{i}: {', '.join(c)}" for i, c in cx)]
    if rep.get("aliases"):
        L += ["", "Aliases the verdicts rely on (check each one):", "", "| Column | Phrases |", "|---|---|"]
        L += [f"| {c} | {cell(list(map(str, ph)) if isinstance(ph, (list, tuple)) else [str(ph)])} |" for c, ph in rep["aliases"].items()]
    if rep.get("uncovered_numbers") is not None:
        un = rep["uncovered_numbers"]
        L += ["", f"Numbers in the write-up that no claim contains: {len(un)}" + (". Add a claim for each finding "
              "number, or say in the review why it needs none." if un else "."), ""]
        L += [f"- line {i}: {n}" for i, n in un[:60]] + ([f"- ... {len(un) - 60} more"] if len(un) > 60 else [])
    if rep.get("level_aliases"):
        L += ["", "Value aliases the direction check relies on (check each one):", "", "| Column = value | Phrases |", "|---|---|"]
        L += [f"| {c} = {lv} | {cell(list(map(str, ph)) if isinstance(ph, list) else [str(ph)])} |"
              for c, lvs in rep["level_aliases"].items() if isinstance(lvs, dict) for lv, ph in lvs.items()]
    if rep.get("not_columns"):
        L += ["", "Phrases read as no column (check each one): " + cell(list(map(str, rep["not_columns"])))]
    if rep.get("alias_changes"):
        L += ["", "**The alias maps changed since the first run written to this JSON file (say why in the review):**", ""]
        L += [f"- {x}" for x in rep["alias_changes"]]
    if rep.get("alias_problems"):
        L += ["", "**Alias problems (fix before trusting the verdicts):**", ""] + [f"- {x}" for x in rep["alias_problems"]]
    L += ["", "CLEAN means none of the implemented rules found a defect between the claim and the computation it "
          "cites. It does not certify that the claim is true or causal, or that the right computation was run."]
    return "\n".join(L) + "\n"


def alias_changes(prev_json: str, rep: dict) -> list[str]:
    """What the alias maps gained or lost since the report last written to `prev_json` (none if no such file)."""
    try:
        with open(prev_json) as f:
            old = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(old, dict):
        return []
    if isinstance(old.get("alias_baseline"), dict):     # the maps of the first run written to this path
        old = old["alias_baseline"]
    rep["alias_baseline"] = {k: old.get(k) for k in ("aliases", "level_aliases", "not_columns")}

    def flat(r):
        out = {(k, json.dumps(c), json.dumps(v, sort_keys=True)) for k in ("aliases", "level_aliases")
               for c, v in (r.get(k) if isinstance(r.get(k), dict) else {}).items()}
        return out | {("not_columns", json.dumps(p), "") for p in (r.get("not_columns") if isinstance(r.get("not_columns"), list) else [])}
    a, b = flat(old), flat(rep)
    fmt = lambda x: f"{x[0]} {x[1]}" + (f": {x[2]}" if x[2] else "")
    return [f"removed {fmt(x)}" for x in sorted(a - b)] + [f"added {fmt(x)}" for x in sorted(b - a)]


def input_problems(ledger, claims) -> list[str]:
    """The shapes the audit relies on, checked once at the door so a malformed file gives a message, not a
    traceback."""
    if not isinstance(ledger, dict):
        return [f"the ledger must be a JSON object, not {type(ledger).__name__}"]
    out = [f"ledger '{k}' must be a list" for k in ("columns", "group_columns", "id_columns", "computations", "not_columns")
           if ledger.get(k) is not None and not isinstance(ledger[k], list)]
    out += [f"ledger '{k}' must be an object" for k in ("derived", "aliases", "level_aliases")
            if ledger.get(k) is not None and not isinstance(ledger[k], dict)]
    if isinstance(ledger.get("computations"), list):
        out += [f"computation {i} is not an object" for i, c in enumerate(ledger["computations"]) if not isinstance(c, dict)]
        out += [f"computation {c.get('id', i)}: 'test' must be text" for i, c in enumerate(ledger["computations"])
                if isinstance(c, dict) and not isinstance(c.get("test") or c.get("tool") or "", str)]
    out += [f"ledger '{k}' must hold column names as text, not {c!r}" for k in ("columns", "group_columns", "id_columns", "derived")
            if isinstance(ledger.get(k), (list, dict)) for c in ledger[k] if not isinstance(c, str)]
    al = ledger.get("aliases")
    out += [f"aliases for {c!r} must be a phrase or a list of phrases" for c, ph in (al.items() if isinstance(al, dict) else ())
            if not isinstance(ph, (str, list))]
    items = claims.get("claims") if isinstance(claims, dict) else claims
    if not isinstance(items, list):
        return out + ["claims must be a list of objects"]
    for i, c in enumerate(items):
        if not isinstance(c, dict):
            out.append(f"claim {i} is not an object")
        elif c.get("text") is not None and not isinstance(c["text"], str):
            out.append(f"claim {c.get('id', i)}: 'text' must be a string")
        elif c.get("stated") is not None and not isinstance(c["stated"], dict):
            out.append(f"claim {c.get('id', i)}: 'stated' must be an object")
        elif isinstance(c.get("stated"), dict):
            st = c["stated"]
            if st.get("at") is not None and not isinstance(st["at"], dict):
                out.append(f"claim {c.get('id', i)}: stated.at must be an object {{\"<path>\": \"<number as written>\"}}")
            if st.get("compare") is not None and not (isinstance(st["compare"], list) and all(
                    isinstance(r, list) and len(r) == 3 for r in st["compare"])):
                out.append(f"claim {c.get('id', i)}: stated.compare must be a list of [left, operator, right]")
            if st.get("context") is not None and not isinstance(st["context"], list):
                out.append(f"claim {c.get('id', i)}: stated.context must be a list of numbers as written")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Claim-computation binding audit")
    ap.add_argument("ledger")
    ap.add_argument("claims", nargs="?")
    ap.add_argument("--paths", metavar="ID", help="list the places in record ID a number can be bound to "
                    "(stated.at), then exit; no claims file is needed")
    ap.add_argument("--out", help="write a Markdown report here")
    ap.add_argument("--json", dest="json_out", help="write the JSON report here")
    ap.add_argument("--report", help="the write-up the claims came from: list its numbers no claim covers")
    ap.add_argument("--strict", action="store_true",
                    help="also fail wrong sign, stated t/F/chi2/d off the record, and group/omnibus mismatches")
    a = ap.parse_args(argv)
    if a.paths:
        try:
            with open(a.ledger) as f:
                c = index_computations(json.load(f))[0].get(a.paths)
        except (OSError, ValueError, AttributeError) as e:
            sys.stderr.write(f"error: cannot read the ledger: {e}\n")
            return 1
        if c is None:
            sys.stderr.write(f"error: no computation {a.paths!r} in the ledger\n")
            return 1
        sys.stdout.write("".join(f"{p} = {v!r}\n" for p, v in result_paths(c.get("result"))) or "(no result)\n")
        return 0
    if not a.claims:
        ap.error("the claims file is required")
    try:
        with open(a.ledger) as f:
            ledger = json.load(f)
        with open(a.claims) as f:
            claims = json.load(f)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"error: cannot read the ledger or claims file: {e}\n")
        return 1
    if isinstance(claims, dict) and "claims" not in claims:  # checked before input_problems: the clearer message
        sys.stderr.write(f"error: {a.claims} has no 'claims' list (keys: {sorted(claims)})\n")
        return 1
    if not (claims.get("claims") if isinstance(claims, dict) else claims):
        sys.stderr.write(f"error: {a.claims} holds no claims\n")
        return 1
    if isinstance(ledger, dict):
        ledger = {k: v for k, v in ledger.items() if v is not None}    # a null field is a missing field
    bad = input_problems(ledger, claims)
    if bad:
        sys.stderr.write("error: " + "; ".join(bad) + "\n")
        return 1
    rep = run(ledger, claims, strict=a.strict)
    if a.report:
        try:
            with open(a.report, encoding="utf-8", errors="replace") as f:
                rtext = f.read()
            rep["uncovered_numbers"] = uncovered_numbers(rtext, claims)
            extra = report_problems(rtext, claims, index_computations(ledger)[0])
            for r in rep["claims"]:
                r["flags"] += extra.get(str(r["id"]), [])
            rep["n_flagged_for_human"] = sum(1 for r in rep["claims"] if r["flags"])
        except OSError as e:
            sys.stderr.write(f"error: cannot read the write-up {a.report}: {e}\n")
            return 1
    if a.json_out:
        rep["alias_changes"] = alias_changes(a.json_out, rep)
    md = to_markdown(rep)
    if a.out:
        with open(a.out, "w") as f:
            f.write(md)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(rep, f, indent=2)
    sys.stdout.write(md)
    if rep["alias_problems"]:
        sys.stderr.write("error: alias problems: " + "; ".join(rep["alias_problems"]) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
