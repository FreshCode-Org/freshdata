"""Deterministic column-name identity across CleanPlan stages (issue #534).

A plan must track its renames explicitly: actions may target the original
(" First Name ") or the normalized ("first_name") name, and both must resolve
to the same column. Legacy plans that carry renames only inside
``column_names`` actions keep working unchanged.
"""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

import freshdata as fd
from freshdata._core.models import ActionRecord, CleanConfig, CleanPlan

DATA = {" First Name ": ["  Amir  ", "  Sara  "], " Last Name ": ["  Gh  ", "  Ko  "]}


def _records(frame: pd.DataFrame) -> dict[str, list[object]]:
    return {str(c): [v for v in frame[c]] for c in frame.columns}


def test_resolve_column_maps_original_and_normalized_names():
    plan = CleanPlan(
        actions=(ActionRecord("strings", "first_name", "strip_strings", {}),),
        rename_map=((" First Name ", "first_name"),),
    )
    assert plan.resolve_column(" First Name ") == "first_name"   # original -> active
    assert plan.resolve_column("first_name") == "first_name"    # already active
    assert plan.resolve_column("other") == "other"               # unknown -> itself


def test_resolve_column_derives_from_column_names_actions_for_legacy_plans():
    plan = CleanPlan(actions=(
        ActionRecord("column_names", " First Name ", "normalize_name", {"to": "first_name"}),
        ActionRecord("strings", "first_name", "strip_strings", {}),
    ))
    assert plan.rename_map == ()
    assert plan.resolve_column(" First Name ") == "first_name"


def test_explicit_rename_map_is_authoritative():
    plan = CleanPlan(
        actions=(ActionRecord("column_names", "a", "normalize_name", {"to": "from_actions"}),),
        rename_map=(("a", "explicit"),),
    )
    assert plan.effective_renames() == {"a": "explicit"}
    assert plan.resolve_column("a") == "explicit"


def test_rename_map_accepts_any_iterable_of_pairs():
    plan = CleanPlan(actions=(), rename_map=[[" First Name ", "first_name"]])
    assert plan.rename_map == ((" First Name ", "first_name"),)


def test_suggest_plan_records_rename_map():
    for frame in (pd.DataFrame(DATA), pl.DataFrame(DATA)):
        plan = fd.suggest_plan(frame)
        assert dict(plan.rename_map) == {" First Name ": "first_name", " Last Name ": "last_name"}
        assert plan.resolve_column(" First Name ") == "first_name"


@pytest.mark.parametrize("frame", [pd.DataFrame(DATA), pl.DataFrame(DATA)])
def test_custom_plan_may_target_original_and_normalized_names(frame):
    # Selective execution: no column_names actions, renames carried by rename_map.
    plan = CleanPlan(
        actions=(
            ActionRecord("strings", "first_name", "strip_strings", {}),   # normalized name
            ActionRecord("strings", " Last Name ", "strip_strings", {}),  # original name
        ),
        rename_map=((" First Name ", "first_name"), (" Last Name ", "last_name")),
    )
    out = fd.apply_plan(frame, plan)
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    out = out.to_pandas() if isinstance(out, pl.DataFrame) else out
    assert list(out.columns) == ["first_name", "last_name"]
    assert _records(out) == {"first_name": ["Amir", "Sara"], "last_name": ["Gh", "Ko"]}


@pytest.mark.parametrize("frame", [pd.DataFrame(DATA), pl.DataFrame(DATA)])
def test_custom_plan_renames_without_column_names_actions(frame):
    # rename_map alone applies the renames, like the column_names stage would.
    plan = CleanPlan(actions=(), rename_map=((" First Name ", "first_name"),))
    out = fd.apply_plan(frame, plan)
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    out = out.to_pandas() if isinstance(out, pl.DataFrame) else out
    assert list(out.columns) == ["first_name", " Last Name "]


@pytest.mark.parametrize("frame", [pd.DataFrame(DATA), pl.DataFrame(DATA)])
def test_rename_map_and_column_names_actions_agree(frame):
    # The shape suggest_plan produces: both spellings, same result as ever.
    plan = CleanPlan(
        actions=(
            ActionRecord("column_names", " First Name ", "normalize_name", {"to": "first_name"}),
            ActionRecord("strings", " First Name ", "strip_strings", {}),
        ),
        rename_map=((" First Name ", "first_name"),),
    )
    out = fd.apply_plan(frame, plan)
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    out = out.to_pandas() if isinstance(out, pl.DataFrame) else out
    assert list(out.columns) == ["first_name", " Last Name "]
    assert out["first_name"].tolist() == ["Amir", "Sara"]


@pytest.mark.parametrize("frame", [pd.DataFrame(DATA), pl.DataFrame(DATA)])
def test_actions_on_missing_columns_still_fail_loudly(frame):
    """A missing column is never silently skipped (issue #534, criterion 2).

    pandas rejects before touching the frame; Polars fails inside the
    expression (pre-existing difference: Polars has no pre-flight check).
    """
    plan = CleanPlan(
        actions=(ActionRecord("strings", "nope", "strip_strings", {}),),
        rename_map=((" First Name ", "first_name"),),
    )
    with pytest.raises((ValueError, pl.exceptions.ColumnNotFoundError), match=r"cannot run|nope"):
        fd.apply_plan(frame, plan)
    if isinstance(frame, pd.DataFrame):
        with pytest.warns(UserWarning, match="Skipped"):
            out = fd.apply_plan(frame, plan, CleanConfig(strict_backend=False))
        assert list(out.columns) == ["first_name", " Last Name "]  # renames applied, action skipped loudly
    else:
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="nope"):
            fd.apply_plan(frame, plan, CleanConfig(strict_backend=False))


def test_to_dict_round_trips_rename_map():
    plan = CleanPlan(actions=(), rename_map=((" First Name ", "first_name"),))
    assert plan.to_dict() == {"actions": [], "rename_map": [[" First Name ", "first_name"]]}
