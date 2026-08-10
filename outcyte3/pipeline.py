"""Prediction pipelines.

``standard`` follows the original OutCyte workflow (Zhao et al. 2019) and the
manuscript operating point: OutCyte-SP assigns each protein by argmax, and only
proteins that are neither signal-peptide nor transmembrane -- the population
OutCyte 3.0 was trained on -- continue to the UPS model. Their ``ups_score`` is
then compared against the calibrated decision threshold. Signal-peptide and
transmembrane proteins keep their OutCyte-SP call and are never relabelled as
UPS or intracellular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .embeddings import compute_embeddings
from .ensemble import Ensemble
from .sp import run_sp

CLASSES = ["transmembrane", "signal_peptide", "ups", "intracellular"]


def _embed_and_score(
    sequences: list[str],
    ensemble: Ensemble,
    device: str,
    progress: bool = True,
) -> np.ndarray:
    needed = sorted({m[0] for m in ensemble.models})
    embeddings = compute_embeddings(sequences, needed, device=device, progress=progress)
    return ensemble.predict_proba(embeddings)


def run_sp_only(df: pd.DataFrame) -> pd.DataFrame:
    sp = run_sp(df["Entry"], df["Sequence"])
    sp = sp.rename(columns={"entry": "Entry"})
    order = ["transmembrane", "signal_peptide", "intracellular"]
    sp["prediction"] = sp[order].to_numpy().argmax(axis=1)
    sp["prediction"] = [order[i] for i in sp["prediction"]]
    return sp


def run_ups_only(
    df: pd.DataFrame,
    ensemble: Ensemble,
    device: str = "cpu",
    progress: bool = True,
) -> pd.DataFrame:
    """OutCyte 3.0 alone, without the OutCyte-SP stage.

    Use this when the input is already restricted to proteins without signal
    peptide or transmembrane domain. ``ups_score`` is compared directly against
    the calibrated threshold, which reproduces the manuscript setting.
    """
    scores = _embed_and_score(list(df["Sequence"]), ensemble, device, progress)
    return pd.DataFrame({
        "Entry": df["Entry"].to_numpy(),
        "ups_score": scores,
        "intracellular": 1.0 - scores,
        # The calibrated cutoff the call was made at, so the CSV is self-
        # contained: prediction == "ups" iff ups_score >= threshold. Same value
        # for every row; written at full precision to match ups_score exactly.
        "threshold": ensemble.threshold,
        "prediction": np.where(scores >= ensemble.threshold, "ups", "intracellular"),
    })


def run_standard(
    df: pd.DataFrame,
    ensemble: Ensemble,
    device: str = "cpu",
    fast: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """OutCyte-SP filter, then OutCyte 3.0 with its calibrated threshold.

    Mirrors the original OutCyte workflow and the manuscript: OutCyte-SP assigns
    each protein by argmax; only proteins it calls neither SP nor TM go on to the
    UPS model, and their ``ups_score`` is thresholded at the calibrated cutoff.
    SP/TM proteins keep their OutCyte-SP call and are never relabelled as UPS.

    (``fast`` is accepted for backwards compatibility but has no effect now: the
    language model is only ever run on the SP/TM-filtered candidate set.)
    """
    sp = run_sp(df["Entry"], df["Sequence"])
    tm = sp["transmembrane"].to_numpy()
    signal = sp["signal_peptide"].to_numpy()
    candidate = sp["intracellular"].to_numpy()  # P(neither SP nor TM)

    # OutCyte-SP hard filter (argmax): a protein is SP or TM unless "neither" is
    # the largest of the three. Only the "neither" proteins reach OutCyte 3.0.
    sp_arg = np.column_stack([tm, signal, candidate]).argmax(axis=1)  # 0=TM 1=SP 2=neither
    is_candidate = sp_arg == 2

    ups_score = np.full(len(df), np.nan)
    selected = np.flatnonzero(is_candidate)
    if len(selected):
        sequences = list(df["Sequence"])
        scores = _embed_and_score([sequences[i] for i in selected], ensemble, device, progress)
        ups_score[selected] = scores

    prediction = np.empty(len(df), dtype=object)
    prediction[sp_arg == 0] = "transmembrane"
    prediction[sp_arg == 1] = "signal_peptide"
    prediction[is_candidate] = np.where(
        ups_score[is_candidate] >= ensemble.threshold, "ups", "intracellular")

    # The calibrated cutoff the ups/intracellular call was made at, so the CSV is
    # self-contained: prediction == "ups" iff ups_score >= threshold. Only the
    # candidate rows were decided this way, so SP/TM rows get NaN (as ups_score
    # does). Written at full precision to match ups_score exactly.
    threshold_col = np.where(is_candidate, ensemble.threshold, np.nan)

    return pd.DataFrame({
        "Entry": df["Entry"].to_numpy(),
        "transmembrane": tm,
        "signal_peptide": signal,
        "candidate": candidate,       # P(neither SP nor TM), from OutCyte-SP
        "ups_score": ups_score,       # OutCyte 3.0 P(UPS | candidate); NaN for SP/TM
        "threshold": threshold_col,   # calibrated cutoff; NaN for SP/TM rows
        "prediction": prediction,
    })
