"""Regression test: the ported OutCyte-SP must match the OutCyte 2.0 output.

The reference CSV was produced by OutCyte 2.0 (`--mode standard_v2`) on
`example/example.fasta`. Only its `transmembrane` and `signal_peptide` columns
come straight from OutCyte-SP; its `intracellular` column is already chained
with the UPS score, so we reconstruct the raw value as 1 - TM - SP.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from outcyte3.fasta import filter_sequences, read_fasta
from outcyte3.sp import run_sp

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-6  # the port is float32-exact; this leaves room for BLAS variation


@pytest.fixture(scope="module")
def comparison() -> pd.DataFrame:
    df, _ = filter_sequences(read_fasta(ROOT / "example" / "example.fasta"))
    predicted = run_sp(df["Entry"], df["Sequence"])
    reference = pd.read_csv(ROOT / "tests" / "reference_outcyte2_sp.csv")
    merged = predicted.merge(reference, on="entry", suffixes=("_new", "_ref"))
    assert len(merged) == len(predicted) > 0, "reference and prediction did not align"
    return merged


@pytest.mark.parametrize("column", ["transmembrane", "signal_peptide"])
def test_matches_outcyte2(comparison: pd.DataFrame, column: str) -> None:
    deviation = np.abs(comparison[f"{column}_new"] - comparison[f"{column}_ref"]).max()
    assert deviation < TOLERANCE, f"{column} deviates by {deviation:.2e}"


def test_raw_intracellular_matches_outcyte2(comparison: pd.DataFrame) -> None:
    expected = 1 - comparison["transmembrane_ref"] - comparison["signal_peptide_ref"]
    deviation = np.abs(comparison["intracellular_new"] - expected).max()
    assert deviation < TOLERANCE, f"intracellular deviates by {deviation:.2e}"


def test_probabilities_sum_to_one(comparison: pd.DataFrame) -> None:
    total = (comparison["transmembrane_new"]
             + comparison["signal_peptide_new"]
             + comparison["intracellular_new"])
    assert np.allclose(total, 1.0, atol=1e-6)
