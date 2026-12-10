# src/freshdata/_core/namespaces.py
"""The ``fresh`` namespace: the public functions as methods on a frame.

``import freshdata`` registers it on ``pandas.DataFrame``, ``polars.DataFrame``
and ``polars.LazyFrame``. Each method calls the function of the same name.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from freshdata._core.engine import apply_plan, clean, profile, suggest_plan
from freshdata._core.models import CleanConfig, CleanPlan, ProfileReport

_registered = False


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


def register() -> None:
    """Attach ``fresh`` to pandas and Polars frames. A second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    pd.api.extensions.register_dataframe_accessor("fresh")(FreshNamespace)
    try:
        import polars as pl
    except ImportError:
        return
    pl.api.register_lazyframe_namespace("fresh")(FreshNamespace)
    pl.api.register_dataframe_namespace("fresh")(FreshNamespace)
