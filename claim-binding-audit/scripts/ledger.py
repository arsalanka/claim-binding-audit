#!/usr/bin/env python3
"""Deterministic computation ledger for analyses (needs pandas + scipy).

Every statistic is computed through this module, which records the test, the exact columns and groups
used, and the full unrounded result under an id it issues. The analyst (or agent) cites those ids in the
write-up; binding_audit.py then checks each claim against the record. No model writes the ledger.

    from ledger import Ledger
    L = Ledger(df, group_columns=["HDF", "TWF"])            # label / target columns
    c = L.ttest("Torque_Nm", by="HDF", a=1, b=0)             # -> "c001"
    L.correlation("Air_temperature_K", "Process_temperature_K")
    L.derive("temp_gap", df.Process_temperature_K - df.Air_temperature_K,
             sources=["Process_temperature_K", "Air_temperature_K"])
    L.anova("Tool_wear_min", by="failure_type")
    L.bh(["c001", "c002", "c003"])                           # Benjamini-Hochberg over a family
    L.save("ledger.json")
    print(L.cite("c001"))   # the record as a sentence fragment: test, columns, groups, t, p, d, means, n, "[c001]"
"""
from __future__ import annotations

import json
import math
import sys
import re

import numpy as np
import pandas as pd
from scipy import stats


def _f(x):
    """Plain float, NaN-safe, never rounded."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x     # inf (e.g. a Fisher zero cell) is not valid JSON


class Ledger:
    def __init__(self, df: pd.DataFrame, group_columns: list[str] | None = None):
        self.df = df.copy()
        self.group_columns = list(group_columns or [])
        self.derived: dict[str, list[str]] = {}
        self.computations: list[dict] = []
        self.maps: dict = {}                    # aliases, level_aliases, not_columns: see set_aliases()

    # ------------------------------------------------------------ bookkeeping
    def _add(self, test, variables, result=None, error=None, args=None) -> str:
        cid = f"c{len(self.computations) + 1:03d}"
        self.computations.append({"id": cid, "test": test, "variables": list(variables),
                                  "args": args or {}, "result": result, "error": error})
        return cid

    def _run(self, test, variables, fn, args=None) -> str:
        try:
            for v in variables:
                if v not in self.df.columns:
                    raise KeyError(f"column {v!r} not found")
            return self._add(test, variables, result=fn(), args=args)
        except Exception as e:  # recorded, never hidden
            return self._add(test, variables, error=f"{type(e).__name__}: {e}", args=args)

    def get(self, cid: str) -> dict:
        c = self._find(cid)
        if c is None:
            raise KeyError(f"{cid!r} is not in the ledger")
        return c

    # ------------------------------------------------------------ features
    def custom(self, test: str, variables: list[str], fn, args=None) -> str:
        """Log any other computation (a model with two terms, a stratified test): fn() returns its result, a
        dict of named numbers. A bare value is stored as {"value": ...}."""
        def run():
            r = fn()
            return r if r is None or isinstance(r, dict) else {"value": _jsonable(r)}
        return self._run(test, variables, run, args=args)

    def derive(self, name: str, values, sources: list[str]) -> str:
        """Add a derived column; the audit treats it as using its source columns."""
        self.df[name] = values
        self.derived[name] = list(sources)
        return name

    # ------------------------------------------------------------ tests
    @staticmethod
    def _coerce(series: pd.Series, lab):
        """Cast a label to the column's type: "1" -> 1 for a numeric column, "True" -> True for bool."""
        if lab is None or lab == "rest":
            return lab
        if pd.api.types.is_bool_dtype(series) and isinstance(lab, str) and lab.lower() in ("true", "false"):
            return lab.lower() == "true"
        if pd.api.types.is_numeric_dtype(series) and isinstance(lab, str):
            try:
                f = float(lab)
            except ValueError:
                return lab
            return int(f) if f == int(f) and pd.api.types.is_integer_dtype(series) else f
        return lab

    def _groups(self, col, by, a, b):
        d = self.df[[col, by]].dropna()
        levels = list(pd.unique(d[by]))
        a, b = self._coerce(d[by], a), self._coerce(d[by], b)
        if a is None and b is None:
            if len(levels) != 2:
                raise ValueError(f"{by!r} has {len(levels)} levels; give a= and b=")
            a, b = sorted(levels, reverse=True)
        elif a is None or b is None:
            known = a if a is not None else b
            if known == "rest" or len(levels) != 2:
                raise ValueError(f"give both a= and b= ({by!r} has {len(levels)} levels: {levels[:10]})")
            other = [lv for lv in levels if lv != known]
            if known not in levels:
                raise ValueError(f"label {known!r} not found in {by!r}; levels: {levels[:10]}")
            a, b = (known, other[0]) if a is not None else (other[0], known)
        for lab in (a, b):
            if lab != "rest" and lab not in levels:
                raise ValueError(f"label {lab!r} not found in {by!r}; levels: {levels[:10]}")
        ga = d.loc[d[by] == a, col].astype(float)
        gb = d.loc[d[by] != a, col].astype(float) if b == "rest" else d.loc[d[by] == b, col].astype(float)
        if len(ga) < 2 or len(gb) < 2:
            raise ValueError(f"group sizes too small (n_a={len(ga)}, n_b={len(gb)}); each group needs n >= 2")
        return a, b, ga, gb

    def ttest(self, col: str, by: str, a=None, b=None, equal_var=False) -> str:
        """Welch t-test of col between group a and group b (b="rest" for a-vs-all-others)."""
        def fn():
            aa, bb, ga_, gb_ = self._groups(col, by, a, b)
            t, p = stats.ttest_ind(ga_, gb_, equal_var=equal_var)
            if _f(t) is None or _f(p) is None:
                raise ValueError("t or p is NaN (constant or degenerate data)")
            sp = math.sqrt(((len(ga_) - 1) * ga_.var() + (len(gb_) - 1) * gb_.var()) / (len(ga_) + len(gb_) - 2))
            out = {"t": _f(t), "p": _f(p), "d": _f((ga_.mean() - gb_.mean()) / sp) if sp else None,
                   "mean_a": _f(ga_.mean()), "mean_b": _f(gb_.mean()), "n_a": len(ga_), "n_b": len(gb_),
                   "group_a": str(aa), "group_b": str(bb), "diff": _f(ga_.mean() - gb_.mean())}
            r = stats.ttest_ind(ga_, gb_, equal_var=equal_var)
            if hasattr(r, "confidence_interval"):             # scipy >= 1.10
                lo, hi = r.confidence_interval()
                out.update({"ci_low": _f(lo), "ci_high": _f(hi)})
            return out
        return self._run("welch_ttest" if not equal_var else "student_ttest", [col, by], fn,
                         args={"column": col, "group_column": by, "group_a": _jsonable(a), "group_b": _jsonable(b)})

    def mannwhitney(self, col: str, by: str, a=None, b=None) -> str:
        def fn():
            aa, bb, ga_, gb_ = self._groups(col, by, a, b)
            u, p = stats.mannwhitneyu(ga_, gb_, alternative="two-sided")
            if _f(u) is None or _f(p) is None:
                raise ValueError("U or p is NaN")
            return {"U": _f(u), "p": _f(p), "median_a": _f(ga_.median()), "median_b": _f(gb_.median()),
                    "n_a": len(ga_), "n_b": len(gb_), "group_a": str(aa), "group_b": str(bb)}
        return self._run("mannwhitney", [col, by], fn, args={"column": col, "group_column": by,
                                                              "group_a": _jsonable(a), "group_b": _jsonable(b)})

    def correlation(self, x: str, y: str, method: str = "pearson") -> str:
        """Pearson / Spearman (records r) or Kendall (records tau; the test is named kendall_correlation)."""
        def fn():
            if method not in ("pearson", "spearman", "kendall"):
                raise ValueError(f"unknown method {method!r}")
            d = self.df[[x, y]].dropna().astype(float)
            if len(d) < 3:
                raise ValueError(f"n = {len(d)}; a correlation needs n >= 3")
            if method == "kendall":
                coef, p = stats.kendalltau(d[x], d[y])
                key = "tau"
            else:
                coef, p = (stats.spearmanr if method == "spearman" else stats.pearsonr)(d[x], d[y])
                key = "r"
            if _f(coef) is None or _f(p) is None:
                raise ValueError("coefficient or p is NaN (constant column?)")
            res = {key: _f(coef), "p": _f(p), "n": len(d)}
            if method == "kendall":
                res["r"] = res["tau"]      # a rank coefficient like Spearman's; the test name says which
            return res
        return self._run(f"{method}_correlation", [x, y], fn, args={"col_a": x, "col_b": y})

    def anova(self, col: str, by: str) -> str:
        """Omnibus one-way ANOVA across all levels of `by` (not a test of any single group)."""
        def fn():
            d = self.df[[col, by]].dropna()
            groups = [g[col].astype(float).values for _, g in d.groupby(by)]
            if len(groups) < 2 or any(len(g) < 1 for g in groups) or sum(len(g) for g in groups) <= len(groups):
                raise ValueError(f"{by!r} has {len(groups)} non-empty levels and too few rows for an ANOVA")
            F, p = stats.f_oneway(*groups)
            if _f(F) is None or _f(p) is None:
                raise ValueError("F or p is NaN (constant data?)")
            allv = np.concatenate(groups)
            sst = float(((allv - allv.mean()) ** 2).sum())
            ssb = float(sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups))
            return {"F": _f(F), "p": _f(p), "k": len(groups), "eta_sq": _f(ssb / sst) if sst > 0 else None,
                    "means": {str(k): _f(v) for k, v in d.groupby(by)[col].mean().items()}}
        return self._run("anova", [col, by], fn, args={"value_column": col, "group_column": by, "omnibus": True})

    def chi_square(self, a: str, b: str) -> str:
        """Pearson chi-square of independence. A 2x2 table gets scipy's Yates correction (recorded as
        yates: true, applied to chi2 and p); Cramer's V is computed from the uncorrected chi2."""
        def fn():
            tab = pd.crosstab(self.df[a], self.df[b])
            if min(tab.shape) < 2:
                raise ValueError(f"contingency table is {tab.shape[0]}x{tab.shape[1]}; both columns need >= 2 levels")
            chi2, p, dof, expected = stats.chi2_contingency(tab)
            chi2_raw = stats.chi2_contingency(tab, correction=False)[0]
            n = tab.values.sum()
            v = math.sqrt(chi2_raw / (n * (min(tab.shape) - 1)))
            if _f(chi2) is None or _f(p) is None:
                raise ValueError("chi2 or p is NaN")
            out = {"chi2": _f(chi2), "p": _f(p), "dof": int(dof), "cramers_v": _f(v), "n": int(n),
                   "yates": bool(tab.shape == (2, 2)), "min_expected": _f(float(expected.min()))}
            if expected.min() < 5:
                out["warning"] = ("an expected count is below 5, so the chi-square p is unreliable; "
                                  + ("use L.fisher(a, b) and cite that" if tab.shape == (2, 2)
                                     else "merge sparse levels or use an exact or permutation test"))
                print(f"[ledger] warning: {out['warning']}", file=sys.stderr)
            return out
        return self._run("chi_square", [a, b], fn, args={"col_a": a, "col_b": b, "omnibus": True})

    def fisher(self, a: str, b: str) -> str:
        """Fisher's exact test on a 2x2 table (use when an expected count is below 5). Records the odds
        ratio, p and the table of counts (table[level of a][level of b])."""
        def fn():
            tab = pd.crosstab(self.df[a], self.df[b])
            if tab.shape != (2, 2):
                raise ValueError(f"Fisher's exact test here needs a 2x2 table; got {tab.shape[0]}x{tab.shape[1]}")
            odds, p = stats.fisher_exact(tab.values)
            return {"odds_ratio": _f(odds), "p": _f(p), "n": int(tab.values.sum()),
                    "table": {str(i): {str(j): int(tab.loc[i, j]) for j in tab.columns} for i in tab.index}}
        return self._run("fisher_exact", [a, b], fn, args={"col_a": a, "col_b": b})

    def rate(self, outcome: str, where: str | None = None) -> str:
        """Proportion of outcome == 1, optionally within a pandas query (recorded verbatim)."""
        def fn():
            d = (self.df.query(where) if where else self.df).dropna(subset=[outcome])
            if len(d) == 0:
                raise ValueError("no rows match the query")
            if not d[outcome].astype(float).isin([0.0, 1.0]).all():
                raise ValueError(f"{outcome!r} must be 0/1 (a rate is the share of 1s); use describe() for a mean")
            return {"proportion": _f(d[outcome].mean()), "n": len(d), "events": int(d[outcome].sum())}
        cols = [outcome]
        if where:
            toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", where)) | set(re.findall(r"`([^`]+)`", where))
            cols += [c for c in self.df.columns if c in toks and c != outcome]
        return self._run("rate", cols, fn, args={"column": outcome, "where": where})

    def set_aliases(self, aliases: dict | None = None, level_aliases: dict | None = None,
                    not_columns: list | None = None) -> None:
        """The everyday words the write-up uses, saved into the ledger for the audit: aliases {column: [phrases]},
        level_aliases {column: {value: [phrases]}}, not_columns [phrases that name no column]. Call it before
        the first audit run; a map given here replaces the one of that name from an earlier save."""
        for k, v in (("aliases", aliases), ("level_aliases", level_aliases), ("not_columns", not_columns)):
            if v is not None:
                want = (list, tuple) if k == "not_columns" else dict
                if not isinstance(v, want):         # the audit cannot read any other shape
                    raise TypeError(f"{k} must be a {'list' if k == 'not_columns' else 'dict'}, not {type(v).__name__}")
                self.maps[k] = v

    def counts(self, col: str, by: str | None = None) -> str:
        """How many rows hold each value of a column (missing values under "missing"), overall or at every
        level of `by`: {"n": .., "counts": {value: n}} or {level: {"n": .., "counts": {..}}}."""
        def one(x):
            out = {"n": int(x.notna().sum()), "counts": {}}
            for k, v in x.value_counts().items():       # 1 and "1" print alike: add them, never overwrite
                out["counts"][str(k)] = out["counts"].get(str(k), 0) + int(v)
            if x.isna().any():
                out["missing"] = int(x.isna().sum())
            return out

        def fn():
            if by is None:
                return one(self.df[col])
            d = self.df[[col, by]].dropna(subset=[by])
            return {str(k): one(g[col]) for k, g in d.groupby(by)}
        return self._run("counts", [col] + ([by] if by else []), fn, args={"column": col, "group_column": by})

    def rates(self, outcome: str, by: str) -> str:
        """Proportion of outcome == 1 at every level of `by`, in one record: {level: {proportion, n, events}}."""
        def fn():
            d = self.df[[outcome, by]].dropna()
            if d[by].nunique() < 2:
                raise ValueError(f"{by!r} has fewer than 2 levels with a recorded {outcome!r}")
            if not d[outcome].astype(float).isin([0.0, 1.0]).all():
                raise ValueError(f"{outcome!r} must be 0/1 (a rate is the share of 1s); use describe() for a mean")
            return {str(k): {"proportion": _f(g[outcome].mean()), "n": len(g), "events": int(g[outcome].sum())}
                    for k, g in d.groupby(by)}
        return self._run("rates_by_group", [outcome, by], fn, args={"column": outcome, "group_column": by})

    def describe(self, col: str, by: str | None = None) -> str:
        """Mean, sd, median, n and missing count of a numeric column, overall or at every level of `by`."""
        def one(x, total):
            x = x.dropna().astype(float)
            return {"mean": _f(x.mean()), "sd": _f(x.std()) if len(x) > 1 else None, "median": _f(x.median()),
                    "min": _f(x.min()), "max": _f(x.max()), "n": len(x), "missing": int(total - len(x))}

        def fn():
            if by is None:
                return one(self.df[col], len(self.df))
            d = self.df[[col, by]].dropna(subset=[by])
            if d[col].notna().sum() == 0:
                raise ValueError(f"{col!r} has no values")
            return {str(k): one(g[col], len(g)) for k, g in d.groupby(by)}
        return self._run("describe", [col] + ([by] if by else []), fn,
                         args={"column": col, "group_column": by})

    def _design(self, outcome, predictors):
        """(y, X, reference levels) on complete cases: numeric predictors as they are, any other column as 0/1
        indicators "<column>[<level>]" against its first level in sorted order."""
        d = self.df[[outcome] + list(predictors)].dropna()
        X, ref = pd.DataFrame(index=d.index), {}
        for c in predictors:
            if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                X[c] = d[c].astype(float)
            else:
                levels = sorted(pd.unique(d[c]), key=str)
                if len(levels) < 2:
                    raise ValueError(f"{c!r} has one level on the complete cases")
                ref[c] = str(levels[0])
                for lv in levels[1:]:
                    X[f"{c}[{lv}]"] = (d[c] == lv).astype(float)
        X.insert(0, "intercept", 1.0)
        if len(X) and np.linalg.matrix_rank(X.to_numpy(dtype=float)) < X.shape[1]:
            raise ValueError("the predictors are collinear or one is constant on the complete cases; "
                             "the coefficients are not identified")
        return d[outcome].astype(float), X, ref

    def logistic(self, outcome: str, predictors: list[str]) -> str:
        """Logistic regression of a 0/1 outcome (needs statsmodels). Records, per term, coef, or (odds ratio),
        ci_low and ci_high (95% interval of the odds ratio) and p; a non-numeric predictor gets one term per
        level, named "<column>[<level>]", against the reference level recorded under "reference"."""
        def fn():
            import statsmodels.api as sm
            y, X, ref = self._design(outcome, predictors)
            if set(pd.unique(y)) - {0.0, 1.0}:
                raise ValueError(f"{outcome!r} must be 0/1")
            m = sm.Logit(y, X).fit(disp=0)
            ci = m.conf_int()
            terms = {t: {"coef": _f(m.params[t]), "or": _f(math.exp(m.params[t])), "ci_low": _f(math.exp(ci.loc[t, 0])),
                         "ci_high": _f(math.exp(ci.loc[t, 1])), "p": _f(m.pvalues[t])} for t in X.columns}
            out = {"n": int(len(y)), "events": int(y.sum()), "pseudo_r2": _f(m.prsquared), "reference": ref,
                   "terms": terms}
            if not (getattr(m, "mle_retvals", None) or {}).get("converged", True):
                out["warning"] = ("the fit did not converge (a level or value may predict the outcome perfectly): "
                                  "its odds ratios and intervals are not estimates")
            return out
        return self._run("logistic_regression", [outcome] + list(predictors), fn,
                         args={"outcome": outcome, "predictors": list(predictors)})

    def linear(self, outcome: str, predictors: list[str]) -> str:
        """Ordinary least squares (needs statsmodels). Records, per term, coef, ci_low, ci_high (95%) and p."""
        def fn():
            import statsmodels.api as sm
            y, X, ref = self._design(outcome, predictors)
            m = sm.OLS(y, X).fit()
            ci = m.conf_int()
            terms = {t: {"coef": _f(m.params[t]), "ci_low": _f(ci.loc[t, 0]), "ci_high": _f(ci.loc[t, 1]),
                         "p": _f(m.pvalues[t])} for t in X.columns}
            return {"n": int(len(y)), "r2": _f(m.rsquared), "adj_r2": _f(m.rsquared_adj), "reference": ref,
                    "terms": terms}
        return self._run("linear_regression", [outcome] + list(predictors), fn,
                         args={"outcome": outcome, "predictors": list(predictors)})

    def paths(self, cid: str) -> list[str]:
        """Every place in a record a number can be bound to (`stated.at` in claims.json), with its value."""
        from binding_audit import result_paths
        return [f"{p} = {v!r}" for p, v in result_paths(self.get(cid)["result"])]

    def _find(self, cid):
        return next((c for c in self.computations if c["id"] == cid), None)

    def bh(self, ids: list[str], alpha: float = 0.05) -> str:
        """Benjamini-Hochberg over the p-values of the given computations; records adjusted q per id.
        An unknown id is a recorded error; members that errored or have no p are listed under "errored"."""
        members = [self._find(i) for i in ids]

        def fn():
            unknown = [i for i, c in zip(ids, members) if c is None]
            if unknown:
                raise KeyError(f"unknown computation id(s) {unknown}")
            ps = [(i, c["result"]["p"]) for i, c in zip(ids, members)
                  if (c.get("result") or {}).get("p") is not None]
            errored = [i for i, c in zip(ids, members) if (c.get("result") or {}).get("p") is None]
            m = len(ps)
            if m == 0:
                raise ValueError("no member has a p-value")
            order = sorted(range(m), key=lambda k: ps[k][1])
            q = [0.0] * m
            prev = 1.0
            for rank in range(m, 0, -1):
                k = order[rank - 1]
                prev = min(prev, ps[k][1] * m / rank)
                q[k] = prev
            return {"alpha": alpha, "m": m, "q": {ps[k][0]: q[k] for k in range(m)},
                    "survivors": [ps[k][0] for k in range(m) if q[k] <= alpha],
                    "n_survivors": sum(1 for k in range(m) if q[k] <= alpha), "errored": errored}
        variables = sorted({v for c in members if c and c.get("result") for v in c["variables"]})
        return self._run("benjamini_hochberg", variables, fn, args={"family": ids})

    # ------------------------------------------------------------ output
    def cite(self, cid: str) -> str:
        """A sentence fragment copied from the record, so numbers in the write-up are never retyped."""
        c = self.get(cid)
        if c["error"] or c["result"] is None:
            return f"[{cid}: ERRORED {c['error'] or 'no result'}]"
        r, a = c["result"], c["args"]
        # p gets 6 significant digits so 0.04996 is not printed as 0.05 (across the threshold)
        fmt = lambda k, x: (f"{x:.6g}" if k == "p" else f"{x:.4g}") if isinstance(x, float) else str(x)  # noqa: E731
        stats_txt = ", ".join(f"{k} = {fmt(k, v)}" for k, v in r.items() if isinstance(v, (int, float)))
        a = dict(a)
        for k in ("group_a", "group_b"):          # the groups actually used, even when a=/b= were omitted
            if k in r:
                a[k] = r[k]
        where = (", ".join(f"{k}={v}" for k, v in a.items() if v is not None and k != "omnibus")
                 or ", ".join(map(str, c.get("variables") or [])))    # custom() without args: name the columns
        warn = f" (warning: {r['warning']})" if isinstance(r.get("warning"), str) else ""
        return f"{c['test']} ({where}): {stats_txt} [{cid}]{warn}"

    def to_dict(self) -> dict:
        cols = [c for c in self.df.columns if c not in self.group_columns and c not in self.derived]
        # a column unique on every row, integer or non-numeric text, is an identifier, not a measurement
        ids = [c for c in self.df.columns if c not in self.derived and self.df[c].notna().all() and self.df[c].is_unique
               and (pd.api.types.is_integer_dtype(self.df[c]) or (not pd.api.types.is_numeric_dtype(self.df[c])
                    and pd.to_numeric(self.df[c], errors="coerce").isna().all()))]
        return {"columns": cols, "group_columns": self.group_columns, "derived": self.derived, "id_columns": ids,
                "computations": self.computations}

    def save(self, path: str) -> None:
        d = self.to_dict()
        try:                                    # keep the alias maps written by hand into an earlier save
            with open(path) as f:
                old = json.load(f)
            d.update({k: old[k] for k in ("aliases", "level_aliases", "not_columns") if isinstance(old, dict) and k in old})
        except (OSError, ValueError):
            pass
        d.update(self.maps)
        with open(path, "w") as f:
            json.dump(d, f, indent=2, default=_jsonable)


def _jsonable(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if x is None or isinstance(x, (str, int, float, bool, list, dict)):
        return x
    return str(x)   # Timestamps, dates, categories, anything else
