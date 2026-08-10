"""The written CSV must not hand a spreadsheet a formula to execute.

`Entry` comes straight from the FASTA header, and Excel and LibreOffice evaluate
a cell whose text begins with =, +, -, @ or a control character. Identifiers are
therefore prefixed with an apostrophe on the way out — and only on the way out,
so that ordinary accessions read normally and callers using the package as a
library still get the raw values.
"""

import pandas as pd
import pytest

from outcyte3.cli import _csv_safe


@pytest.mark.parametrize("entry", [
    "=cmd|'/c calc'!A1",
    "+1+1",
    "-2+3",
    "@SUM(A1)",
    "\tHYPERLINK",
    "\rX",
])
def test_formula_triggers_are_neutralised(entry: str) -> None:
    assert _csv_safe(pd.Series([entry]))[0] == "'" + entry


@pytest.mark.parametrize("entry", [
    "P12345",
    "sp|P0DTC2|SPIKE_SARS2",
    "tr|A0A024R161|A0A024R161_HUMAN",
    "Q9Y6K9",
    "seq1",
    "",                      # empty is not a formula trigger; must stay empty
])
def test_ordinary_identifiers_are_untouched(entry: str) -> None:
    assert _csv_safe(pd.Series([entry]))[0] == entry


def test_whole_column_is_processed() -> None:
    entries = pd.Series(["P12345", "=BAD()", "Q9Y6K9", "@BAD"])
    assert _csv_safe(entries) == ["P12345", "'=BAD()", "Q9Y6K9", "'@BAD"]
