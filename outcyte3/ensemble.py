"""Loading and applying the OutCyte 3.0 ensembles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"

# Two ensembles ship with the tool. They differ in whether Ankh is included,
# which is both an accuracy and a licensing decision -- see README.
VARIANTS = {
    "full": {
        "file": "final_ensemble.joblib",
        "label": "4-model ensemble (ESM-2, Ankh, ESM-C 300M, ESM-C 600M)",
        "licence": "CC BY-NC-SA 4.0 (inherited from Ankh) -- non-commercial use only",
        "restricted": True,
    },
    "open": {
        "file": "final_ensemble_no_ankh.joblib",
        "label": "3-model ensemble (ESM-2, ESM-C 300M, ESM-C 600M)",
        "licence": "MIT",
        "restricted": False,
    },
}


@dataclass
class Ensemble:
    """A trained OutCyte 3.0 ensemble with its calibrated decision threshold."""

    variant: str
    models: list
    threshold: float
    embedding_names: list[str]

    @property
    def label(self) -> str:
        return VARIANTS[self.variant]["label"]

    @property
    def licence(self) -> str:
        return VARIANTS[self.variant]["licence"]

    @property
    def restricted(self) -> bool:
        return VARIANTS[self.variant]["restricted"]

    def predict_proba(self, embeddings: dict[str, np.ndarray]) -> np.ndarray:
        """Soft-voting ensemble probability that a protein is UPS.

        ``embeddings`` maps embedding name to a ``(n, dim)`` matrix whose rows
        are in the order the predictions should be returned in. The result is
        conditional on the protein being neither SP nor TM, because that is the
        population the models were trained on.
        """
        n = len(next(iter(embeddings.values())))
        probs = np.zeros(n, dtype=np.float64)
        for emb_name, _model_type, _hp_name, clf in self.models:
            probs += clf.predict_proba(embeddings[emb_name])[:, 1]
        return probs / len(self.models)


def load_ensemble(variant: str = "full") -> Ensemble:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ensemble variant {variant!r}; expected one of {list(VARIANTS)}")

    path = MODEL_DIR / VARIANTS[variant]["file"]
    if not path.exists():
        raise FileNotFoundError(f"Ensemble file not found: {path}")

    payload = joblib.load(path)
    return Ensemble(
        variant=variant,
        models=payload["models"],
        threshold=float(payload["threshold"]),
        embedding_names=list(payload["embedding_names"]),
    )
