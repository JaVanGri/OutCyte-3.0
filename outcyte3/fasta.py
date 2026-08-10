"""FASTA reading and input validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Characters accepted in an input sequence (standard 20 plus ambiguity codes).
ALLOWED = set("ABCDEFGHIKLMNOPQRSTUVWXYZ")

MIN_LENGTH = 20
MAX_LENGTH = 2700


def read_fasta(path: str | Path) -> pd.DataFrame:
    """Read a FASTA file into a DataFrame with columns ``Entry`` and ``Sequence``.

    The entry name is the first whitespace-delimited token of the header, which
    keeps UniProt-style ``sp|P05230|FGF1_HUMAN`` identifiers intact.
    """
    entries: list[str] = []
    chunks: list[list[str]] = []

    # Explicit encoding: the platform default is cp1252 on Windows, which
    # raises on non-ASCII bytes that occasionally appear in FASTA headers.
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                entries.append(line[1:].split()[0] if len(line) > 1 else "")
                chunks.append([])
            elif chunks:
                chunks[-1].append(line)

    if not entries:
        raise ValueError(f"No FASTA records found in {path}")

    return pd.DataFrame({
        "Entry": entries,
        "Sequence": ["".join(c).upper().replace("*", "") for c in chunks],
    })


def filter_sequences(
    df: pd.DataFrame,
    min_length: int = MIN_LENGTH,
    max_length: int = MAX_LENGTH,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop records the models cannot score and report why.

    Length bounds match those used when the models were trained; sequences
    outside them are outside the calibrated range.
    """
    skipped: list[str] = []
    keep = []

    for _, row in df.iterrows():
        entry, seq = row["Entry"], row["Sequence"]
        if not seq:
            skipped.append(f"{entry}: empty sequence")
        elif len(seq) < min_length:
            skipped.append(f"{entry}: shorter than {min_length} residues ({len(seq)})")
        elif len(seq) > max_length:
            skipped.append(f"{entry}: longer than {max_length} residues ({len(seq)})")
        elif not set(seq) <= ALLOWED:
            bad = "".join(sorted(set(seq) - ALLOWED))
            skipped.append(f"{entry}: invalid characters ({bad})")
        else:
            keep.append(True)
            continue
        keep.append(False)

    return df[pd.Series(keep, index=df.index)].reset_index(drop=True), skipped
