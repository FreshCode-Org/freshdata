# src/freshdata/_core/namespaces.py
"""The ``freshdata`` namespace: the public functions as methods on a frame.

``import freshdata`` registers it on ``pandas.DataFrame``, ``polars.DataFrame``
and ``polars.LazyFrame``. Each method calls the function of the same name.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from freshdata._core.engine import apply_plan, clean, profile, suggest_plan
from freshdata._core.models import CleanConfig, CleanPlan, ProfileReport

NAME = "freshdata"


class FreshNamespace:
    def __init__(self, frame: Any) -> None:
        self._frame = frame

    def profile(self) -> ProfileReport:
        return profile(self._frame)

    def suggest_plan(self, config: CleanConfig | None = None) -> CleanPlan:
        return suggest_plan(self._frame, config)

    def apply_plan(
        self, plan: CleanPlan, config: CleanConfig | None = None, return_report: bool = False
    ) -> Any:
        return apply_plan(self._frame, plan, config, return_report=return_report)

    def clean(
        self, config: CleanConfig | None = None, return_report: bool = False, **overrides: Any
    ) -> Any:
        return clean(self._frame, config, return_report=return_report, **overrides)


def _is_ours(frame_type: type) -> bool:
    """True when ``frame_type.freshdata`` is already this namespace.

    The check is by name, not identity: a reload makes a new class object.
    """
    existing = getattr(frame_type, NAME, None)
    return (
        getattr(existing, "__name__", None) == "FreshNamespace"
        and getattr(existing, "__module__", None) == __name__
    )


def register() -> None:
    """Attach ``freshdata`` to pandas and Polars frames. A second call does nothing.

    If another library owns the name ``freshdata``, pandas and Polars warn and
    freshdata takes the name.
    """
    if not _is_ours(pd.DataFrame):
        pd.api.extensions.register_dataframe_accessor(NAME)(FreshNamespace)
    try:
        import polars as pl
    except ImportError:
        return
    if not _is_ours(pl.LazyFrame):
        pl.api.register_lazyframe_namespace(NAME)(FreshNamespace)
    if not _is_ours(pl.DataFrame):
        pl.api.register_dataframe_namespace(NAME)(FreshNamespace)
