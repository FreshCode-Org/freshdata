# src/freshdata/_core/backends.py
from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterable
from numbers import Real
from typing import TYPE_CHECKING, Any

import pandas as pd

from freshdata._core.models import (
    ActionRecord,
    CleanConfig,
    CleanPlan,
    ColumnProfile,
    ProfileReport,
)
from freshdata._core.stages import (
    CURRENCY_REGEX,
    _impute_strategy,
    _is_protected,
    _normalize_name,
    _outlier_strategy,
    _strip_str,
    flag_column,
    normalize_config,
    stage_column_names,
    stage_dtypes,
    stage_duplicates,
    stage_missing,
    stage_outliers,
    stage_strings,
)

if TYPE_CHECKING:
    import polars as pl

def _reject(a: ActionRecord, cfg: CleanConfig, backend: str, reason: str = "unknown action") -> None:
    """Refuse an action the backend cannot run: raise when strict, else warn and skip."""
    msg = f"{backend} backend cannot run {a.stage}/{a.action} on column {a.column!r}: {reason}"
    if cfg.strict_backend:
        raise ValueError(f"{msg}. Fix the plan, or set CleanConfig(strict_backend=False) to skip it with a warning.")
    warnings.warn(f"{msg}. Skipped.", UserWarning, stacklevel=4)

def _skip_currency(a: ActionRecord, col: str, skipped: list[ActionRecord]) -> None:
    """Record and warn that a replayed parse_currency step left the column unchanged."""
    skipped.append(a)
    warnings.warn(
        f"parse_currency skipped on column {col!r}: it has values that are not currency strings. "
        "The column is unchanged.",
        UserWarning,
        stacklevel=4,
    )

def _bounds(a: ActionRecord) -> tuple[float, float] | None:
    lower, upper = a.parameters.get("lower"), a.parameters.get("upper")
    if isinstance(lower, Real) and isinstance(upper, Real):
        return float(lower), float(upper)
    return None

def _first_mode(s: pd.Series) -> Any:
    modes = s.mode()
    return None if modes.empty else modes.iloc[0]

_PANDAS_FILLS = {
    ("missing", "impute_median"): lambda s: s.median(),
    ("missing", "impute_mean"): lambda s: s.mean(),
    ("missing", "impute_mode"): _first_mode,
}

class PandasBackend:
    def profile(self, df: pd.DataFrame) -> ProfileReport:
        cols = {}
        for col in df.columns:
            s = df[col]
            nulls = int(s.isna().sum())
            role = "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"
            cols[str(col)] = ColumnProfile(
                name=str(col),
                inferred_role=role,
                null_count=nulls,
                null_ratio=nulls / max(len(df), 1),
                unique_count=int(s.nunique()),
                sample_values=tuple(s.dropna().head(3).tolist()),
            )
        return ProfileReport(row_count=len(df), column_count=len(df.columns), columns=cols)

    def suggest_plan(self, df: pd.DataFrame, cfg: CleanConfig) -> CleanPlan:
        actions = []
        cfg_eff = normalize_config(cfg)
        cur = df
        for stage in (stage_column_names, stage_strings, stage_dtypes, stage_duplicates, stage_missing, stage_outliers):
            cur, act = stage(cur, cfg_eff)
            actions.extend(act)
        return _plan_with_rename_map(actions)

    def apply_plan(self, df: pd.DataFrame, plan: CleanPlan, cfg: CleanConfig) -> pd.DataFrame:
        out = df.copy()
        self.skipped: list[ActionRecord] = []
        # Execute explicitly planned actions. The renames the plan records win
        # over any its actions also imply, so a hand-built plan's explicit
        # rename_map is the one that runs (#534).
        renames = _effective_renames(plan)
        # Resolve against the full map, so a plan built before the field
        # existed (renames only implied by its actions) resolves too.
        plan = dataclasses.replace(plan, rename_map=renames)
        if renames:
            out = out.rename(columns=renames)

        for a in plan.actions:
            key = (a.stage, a.action)
            if key == ("column_names", "normalize_name"):
                continue
            if key == ("duplicates", "drop_duplicates"):
                mask = ~out.duplicated().to_numpy()
                out = out[mask].reset_index(drop=True)
                continue

            col = plan.resolve_column(a.column)
            if col not in out.columns:
                _reject(a, cfg, "pandas", f"column {a.column!r} resolves to {col!r}, which is not in the frame")
                continue
            s = out[col]

            if key == ("strings", "strip_strings"):
                if pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
                    out[col] = s.astype(object).apply(_strip_str)
            elif key == ("dtypes", "parse_currency"):
                text = s.astype(str).str.strip()
                invalid_mask = (
                    s.notna()
                    & text.ne("")
                    & ~text.str.fullmatch(CURRENCY_REGEX)
                )
                if invalid_mask.any():
                    _skip_currency(a, col, self.skipped)
                    continue
                cleaned = s.astype(str).str.replace(
                    r"[^\d.-]", "", regex=True
                )
                out[col] = pd.to_numeric(cleaned, errors="coerce")
            elif key in _PANDAS_FILLS:
                val = a.parameters.get("value")
                if val is None:  # plans from the Polars planner carry no value
                    val = _PANDAS_FILLS[key](s)
                if val is not None and not pd.isna(val):
                    out[col] = s.fillna(val)
            elif key == ("missing", "impute_ffill"):
                out[col] = s.ffill()
            elif key == ("missing", "drop_nulls"):
                out = out[s.notna().to_numpy()].reset_index(drop=True)
            elif key in _BOUNDED_ACTIONS:
                bounds = _bounds(a)
                if bounds is None:
                    _reject(a, cfg, "pandas", "parameters need numeric 'lower' and 'upper'")
                elif a.action == "clip_iqr":
                    out[col] = s.clip(lower=bounds[0], upper=bounds[1])
                elif a.action == "flag_iqr":
                    out[flag_column(col, out.columns)] = (s < bounds[0]) | (s > bounds[1])
                else:
                    mask = (s.between(*bounds) | s.isna()).to_numpy()
                    out = out[mask].reset_index(drop=True)
            else:
                _reject(a, cfg, "pandas")
        return out

def _uncounted(cost: str) -> str:
    # ponytail: Polars plans count only what the planning query gets for free (null counts).
    # Strip and IQR-fence counts added ~60% to plan time on the CI perf gate.
    return f"rows_affected not computed on Polars: counting needs {cost}"


def _implied_renames(actions: Iterable[ActionRecord]) -> dict[str, str]:
    """The renames a plan's normalize_name actions imply, original -> applied name."""
    return {
        a.column: a.parameters["to"] for a in actions
        if a.stage == "column_names" and a.action == "normalize_name"
    }


def _effective_renames(plan: CleanPlan) -> dict[str, str]:
    """The renames apply performs: the plan's explicit rename_map wins over the
    ones its own normalize_name actions imply (#534).

    Both backends apply the whole map as one simultaneous rename, so a name
    that is both a source and a target — a swap, a chain — is ambiguous: the
    same key could mean the data leaving it or the data entering it. Such a
    map is rejected up front rather than resolved by guesswork. suggest_plan
    never produces one (its keys are un-normalized names, its values
    normalized ones), so only hand-built plans can hit this.
    """
    renames = _implied_renames(plan.actions)
    renames.update(plan.rename_map)
    overlap = sorted(set(renames) & set(renames.values()))
    if overlap:
        raise ValueError(
            f"rename_map is ambiguous: {', '.join(repr(n) for n in overlap)} appear as both source "
            "and target names. Apply performs every rename at once, so the same name could mean the data "
            "leaving it or the data entering it. Split the renames into separate applies, each with "
            "source and target names disjoint."
        )
    return renames


def _plan_with_rename_map(actions: list[ActionRecord]) -> CleanPlan:
    """A plan carrying its renames as an explicit field, so apply — or any reader
    of a saved plan — resolves column names without replaying the stages (#534)."""
    return CleanPlan(actions=tuple(actions), rename_map=_implied_renames(actions))

_OUTLIER_ACTIONS = {"clip": "clip_iqr", "drop": "drop_outliers", "flag": "flag_iqr"}
_BOUNDED_ACTIONS = {("outliers", v) for v in _OUTLIER_ACTIONS.values()}

def _pl_mode(expr: pl.Expr) -> pl.Expr:
    # Smallest of the most frequent non-null values: the same tie-break as pandas Series.mode().
    return expr.drop_nulls().mode().sort().first()

class PolarsBackend:
    def profile(self, df: pl.DataFrame | pl.LazyFrame) -> ProfileReport:
        import polars as pl

        lf = df.lazy()
        schema = lf.collect_schema()
        # One aggregate query (row 0 holds every statistic), the same for DataFrame and LazyFrame input.
        row = lf.select(
            pl.len().alias("rows"),
            *(pl.col(c).null_count().alias(f"n{i}") for i, c in enumerate(schema)),
            *(pl.col(c).drop_nulls().n_unique().alias(f"u{i}") for i, c in enumerate(schema)),
        ).collect().row(0, named=True)
        row_count = row["rows"]
        cols = {}
        for i, (name, dtype) in enumerate(schema.items()):
            nulls = row[f"n{i}"]
            cols[name] = ColumnProfile(
                name=name,
                inferred_role="numeric" if dtype.is_numeric() else "categorical",
                null_count=nulls,
                null_ratio=nulls / max(row_count, 1),
                unique_count=row[f"u{i}"],
                sample_values=(),
            )
        return ProfileReport(row_count=row_count, column_count=len(schema), columns=cols)

    def suggest_plan(self, df: pl.DataFrame | pl.LazyFrame, cfg: CleanConfig) -> CleanPlan:
        import polars as pl

        schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
        actions: list[ActionRecord] = []
        cfg_eff = normalize_config(cfg)
        bounded: dict[str, tuple[pl.Expr, str]] = {}
        counts: dict[int, pl.Expr] = {}  # action index -> rows_affected, filled by the one query below
        # action index -> keep it? Like pandas, plan no fill that changes no cell, so int columns stay int.
        keep: dict[int, pl.Expr] = {}

        def add(action: ActionRecord, count: pl.Expr | None = None, when: pl.Expr | None = None) -> None:
            if count is not None:
                counts[len(actions)] = count
            if when is not None:
                keep[len(actions)] = when
            actions.append(action)

        for orig, dtype in schema.items():
            name = _normalize_name(orig) if cfg_eff.normalize_names else orig
            if name != orig:
                add(ActionRecord("column_names", orig, "normalize_name", {"to": name}))
            if _is_protected(name, cfg_eff):
                continue

            col = pl.col(orig)
            if cfg_eff.strip_strings and (dtype == pl.Utf8 or dtype == pl.String):
                add(ActionRecord("strings", name, "strip_strings", {}, rationale=_uncounted("a per-cell string pass")))
            # Mirror the pandas stage order: IQR bounds see the imputed column.
            base = col
            impute_strat = _impute_strategy(name, cfg_eff)
            nulls = col.null_count()
            fillable = (nulls > 0) & (nulls < pl.len())
            if impute_strat == "drop":
                add(ActionRecord("missing", name, "drop_nulls", {}), nulls, (nulls > 0) | (pl.len() == 0))
            elif impute_strat == "mode":
                add(ActionRecord("missing", name, "impute_mode", {}), nulls, fillable)
                base = base.fill_null(_pl_mode(base))
            elif impute_strat == "ffill":
                base = base.forward_fill()
                filled = nulls - base.null_count()
                add(ActionRecord("missing", name, "impute_ffill", {}), filled, filled > 0)
            elif dtype.is_numeric() and impute_strat in ("median", "auto"):
                add(ActionRecord("missing", name, "impute_median", {}), nulls, fillable)
                base = base.fill_null(base.median())
            elif dtype.is_numeric() and impute_strat == "mean":
                add(ActionRecord("missing", name, "impute_mean", {}), nulls, fillable)
                base = base.fill_null(base.mean())

            outlier_strat = _outlier_strategy(name, cfg_eff)
            if dtype.is_numeric() and outlier_strat in _OUTLIER_ACTIONS:
                bounded[name] = (base, _OUTLIER_ACTIONS[outlier_strat])
        if cfg_eff.drop_duplicates:
            add(ActionRecord("duplicates", "*", "drop_duplicates", {}, rationale=_uncounted("a full-row hash")))

        k = cfg_eff.iqr_factor
        stat_exprs = [e.alias(f"c{i}") for i, e in counts.items()] + [e.alias(f"k{i}") for i, e in keep.items()]
        for i, (base, _) in enumerate(bounded.values()):
            stat_exprs += [base.count().alias(f"n{i}"),
                           base.quantile(0.25, interpolation="linear").alias(f"q25_{i}"),
                           base.quantile(0.75, interpolation="linear").alias(f"q75_{i}")]
        if not stat_exprs:
            return _plan_with_rename_map(actions)
        # One 1-row aggregate query; apply_plan itself never collects.
        stats = df.lazy().select(stat_exprs).collect().row(0, named=True)
        actions = [
            dataclasses.replace(a, rows_affected=int(stats[f"c{i}"] or 0)) if i in counts else a
            for i, a in enumerate(actions) if stats.get(f"k{i}", True)
        ]
        out_names = {a.parameters["to"] for a in actions if a.action == "normalize_name"} | set(schema)
        bounded_actions = []
        for i, (name, (_, action)) in enumerate(bounded.items()):
            if stats[f"n{i}"] < 4:
                continue
            if action == "flag_iqr":
                flag_column(name, out_names)
            q25, q75 = stats[f"q25_{i}"], stats[f"q75_{i}"]
            iqr = q75 - q25
            lower, upper = q25 - k * iqr, q75 + k * iqr
            bounded_actions.append(ActionRecord("outliers", name, action, {"lower": float(lower), "upper": float(upper)},
                                                rationale=_uncounted("a second pass against the IQR fences")))
        # Keep the established order: outlier actions come before drop_duplicates.
        if cfg_eff.drop_duplicates:
            actions[-1:-1] = bounded_actions
        else:
            actions += bounded_actions
        return _plan_with_rename_map(actions)

    def apply_plan(self, df: pl.DataFrame | pl.LazyFrame, plan: CleanPlan, cfg: CleanConfig) -> pl.DataFrame | pl.LazyFrame:
        import polars as pl

        self.skipped: list[ActionRecord] = []
        cur = df
        # 1. Renames. The renames the plan records win over any its actions
        #    also imply, so a hand-built plan's explicit rename_map is the one
        #    that runs (#534).
        renames = _effective_renames(plan)
        # Resolve against the full map, so a plan built before the field
        # existed (renames only implied by its actions) resolves too.
        plan = dataclasses.replace(plan, rename_map=renames)
        if renames:
            cur = cur.rename(renames)
        frame_names = set(cur.collect_schema().names())  # schema only, no data

        # 2. Column expressions, chained per column so actions compose in plan order.
        #    Row filters run after the fused with_columns, on the transformed columns.
        exprs: dict[str, pl.Expr] = {}
        filters: list[pl.Expr] = []
        flags: dict[str, pl.Expr] = {}
        dedup = False
        for a in plan.actions:
            key = (a.stage, a.action)
            if key == ("column_names", "normalize_name"):
                continue
            if key == ("duplicates", "drop_duplicates"):
                dedup = True
                continue
            col_name = plan.resolve_column(a.column)
            if col_name not in frame_names:
                _reject(a, cfg, "polars", f"column {a.column!r} resolves to {col_name!r}, which is not in the frame")
                continue
            expr = exprs.get(col_name, pl.col(col_name))
            val = a.parameters.get("value")
            if key == ("strings", "strip_strings"):
                exprs[col_name] = expr.str.strip_chars()
            elif key == ("dtypes", "parse_currency"):
                text = expr.cast(pl.String).str.strip_chars()
                invalid = (
                    expr.is_not_null()
                    & text.ne("")
                    & ~text.str.contains(CURRENCY_REGEX.pattern)
                )
                validation = cur.select(
                    invalid.any().alias("has_invalid")
                )

                if isinstance(validation, pl.LazyFrame):
                    has_invalid = validation.collect().item()
                else:
                    has_invalid = validation.item()
                if has_invalid:
                    _skip_currency(a, col_name, self.skipped)
                    continue
                exprs[col_name] = (
                    expr.cast(pl.String)
                    .str.replace_all(r"[^\d.-]", "")
                    .cast(pl.Float64, strict=False)
                )
            elif key == ("missing", "impute_median"):
                exprs[col_name] = expr.fill_null(val if val is not None else expr.median())
            elif key == ("missing", "impute_mean"):
                exprs[col_name] = expr.fill_null(val if val is not None else expr.mean())
            elif key == ("missing", "impute_mode"):
                exprs[col_name] = expr.fill_null(val if val is not None else _pl_mode(expr))
            elif key == ("missing", "impute_ffill"):
                exprs[col_name] = expr.forward_fill()
            elif key == ("missing", "drop_nulls"):
                filters.append(pl.col(col_name).is_not_null())
            elif key in _BOUNDED_ACTIONS:
                bounds = _bounds(a)
                if bounds is None:
                    _reject(a, cfg, "polars", "parameters need numeric 'lower' and 'upper'")
                elif a.action == "clip_iqr":
                    exprs[col_name] = expr.clip(*bounds)
                elif a.action == "flag_iqr":
                    names = cur.collect_schema().names()  # schema only, no data
                    flags[flag_column(col_name, names)] = ((expr < bounds[0]) | (expr > bounds[1])).fill_null(False)
                else:
                    filters.append(pl.col(col_name).is_between(*bounds) | pl.col(col_name).is_null())
            else:
                _reject(a, cfg, "polars")
        if exprs or flags:
            cur = cur.with_columns(e.alias(c) for c, e in {**exprs, **flags}.items())
        if filters:
            cur = cur.filter(*filters)

        # 3. Duplicates
        if dedup:
            if isinstance(cur, pl.LazyFrame):
                cur = cur.unique(maintain_order=False)
            else:
                cur = cur.unique()
        return cur

def resolve_backend(df: Any) -> PandasBackend | PolarsBackend:
    if isinstance(df, pd.DataFrame):
        return PandasBackend()
    if type(df).__module__.split(".")[0] == "polars":
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Polars is not installed. Run: pip install polars"
            ) from exc
        if isinstance(df, (pl.DataFrame, pl.LazyFrame)):
            return PolarsBackend()
    raise TypeError(f"Unsupported frame type: {type(df).__name__}. freshdata supports pandas.DataFrame, polars.DataFrame, and polars.LazyFrame.")
