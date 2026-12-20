"""The messy-CSV benchmark compares like with like: each hand-written runner gives freshdata's frame."""

import pytest

pytest.importorskip("polars")

from benchmarks.bench_messy_csv import check


def test_hand_written_runners_match_freshdata():
    check(2_000)
