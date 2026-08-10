"""OutCyte-SP: signal peptide / transmembrane / intracellular prediction.

Ported unchanged (numerically) from OutCyte 2.0, which in turn builds on
Linlin Zhao's original OutCyte. Both are MIT licensed -- see
``models/LICENSE.outcyte-sp``.

The model is an ensemble of small CNNs operating on a one-hot encoding of the
first 70 residues. Each submodel emits a softmax over three classes; the
ensemble averages them.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_MODEL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models", "parameter_sp")

# One-hot alphabet and column order of the original implementation. Do not
# reorder -- the stored weights depend on it.
_AA_ORDER = ["G", "P", "A", "V", "L", "I", "M", "C", "F", "Y", "W",
             "H", "K", "R", "Q", "N", "E", "D", "S", "T"]
_AA_INDEX = {aa: i for i, aa in enumerate(_AA_ORDER)}

# Non-standard residues are folded onto chemically similar standard ones.
_REPLACE = {"X": "Q", "Z": "E", "B": "N", "U": "C", "J": "L", "O": "K"}

_WINDOW = 70


def _replace_uncommon(seq: str) -> str:
    for src, dst in _REPLACE.items():
        seq = seq.replace(src, dst)
    return seq


def _one_hot(seq: str) -> np.ndarray:
    """One-hot encode the first 70 residues, zero-padded if shorter."""
    seq = _replace_uncommon(seq.replace("\r", "").upper())[:_WINDOW]
    ohk = np.zeros((_WINDOW, 20), dtype=np.float32)
    for i, aa in enumerate(seq):
        idx = _AA_INDEX.get(aa)
        if idx is not None:
            ohk[i, idx] = 1.0
    return ohk


def _convert_kernel(kernel: np.ndarray) -> np.ndarray:
    """Flip kernel spatial dimensions (Theano -> PyTorch convention)."""
    kernel = np.asarray(kernel)
    if not 3 <= kernel.ndim <= 5:
        raise ValueError(f"Invalid kernel shape: {kernel.shape}")
    slices = [slice(None, None, -1) for _ in range(kernel.ndim)]
    slices[:2] = [slice(None), slice(None)]
    return np.copy(kernel[tuple(slices)])


def _load_weights(path: str) -> dict[str, np.ndarray]:
    weights = {}
    for entry in sorted(os.listdir(path)):
        if not entry.endswith(".h5"):
            continue
        name = entry.split(".")[0]
        with h5py.File(os.path.join(path, entry), "r") as h5f:
            weights[name] = h5f[name][:]
    return weights


def _relu(x: np.ndarray) -> np.ndarray:
    return x * (x > 0)


def _forward(ohk: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Single submodel forward pass. Mirrors the original mixed numpy/torch path."""
    n = ohk.shape[0]
    inputs = torch.from_numpy(ohk.reshape((n, 1, _WINDOW, 20))).float()

    layer0_w = torch.from_numpy(_convert_kernel(w["layer0_w"])).float()
    layer0_b = torch.from_numpy(w["layer0_b"]).float()
    layer1_w = torch.from_numpy(_convert_kernel(w["layer1_w"])).float()
    layer1_b = torch.from_numpy(w["layer1_b"]).float()

    conv0_out = F.conv2d(inputs, layer0_w, layer0_b)
    layer0_out = torch.from_numpy(_relu(conv0_out.detach().numpy()))

    conv1_out = F.conv1d(layer0_out.squeeze(dim=3), layer1_w.squeeze(), layer1_b, padding=15)
    layer1_out = np.max(_relu(conv1_out.detach().numpy()), axis=2).reshape(n, 15)

    dense_out = _relu(np.matmul(layer1_out, w["layer2_w"]) + w["layer2_b"])
    logits = np.matmul(dense_out, w["softmax_w"]) + w["softmax_b"]
    return F.softmax(torch.from_numpy(logits), dim=1).detach().numpy()


def run_sp(entries, sequences, batch_size: int = 4096) -> pd.DataFrame:
    """Predict signal peptide / transmembrane / intracellular probabilities.

    Returns a DataFrame with columns ``entry``, ``transmembrane``,
    ``signal_peptide`` and ``intracellular``; the three probabilities sum to 1.
    """
    entries = list(entries)
    ohk = np.array([_one_hot(s) for s in sequences], dtype=np.float32)

    submodels = sorted(
        d for d in os.listdir(_MODEL_DIR) if os.path.isdir(os.path.join(_MODEL_DIR, d))
    )
    if not submodels:
        raise FileNotFoundError(f"No OutCyte-SP submodels found in {_MODEL_DIR}")

    scores = np.zeros((len(entries), 3), dtype=np.float64)
    for name in submodels:
        w = _load_weights(os.path.join(_MODEL_DIR, name))
        for start in range(0, len(entries), batch_size):
            chunk = ohk[start:start + batch_size]
            scores[start:start + batch_size] += _forward(chunk, w)
    scores /= len(submodels)

    return pd.DataFrame({
        "entry": entries,
        "transmembrane": scores[:, 2],
        "signal_peptide": scores[:, 1],
        "intracellular": scores[:, 0],
    })
