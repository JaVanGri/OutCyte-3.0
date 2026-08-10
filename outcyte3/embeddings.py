"""Protein language model embeddings.

Each protein is represented by the mean-pooled last hidden state of the model.
"""

from __future__ import annotations

import os
import re

import numpy as np
import torch

MAX_SEQ_LEN = 2700

CONFIG = {
    "ankh": {
        "backend": "transformers",
        "name": "ElnaggarLab/ankh-base",
        "is_seq2seq": True,
        "tokenizer_trust_remote_code": True,
        "model_trust_remote_code": False,
    },
    "esm2_t30": {
        "backend": "transformers",
        "name": "facebook/esm2_t30_150M_UR50D",
        "is_seq2seq": False,
        "tokenizer_trust_remote_code": True,
        "model_trust_remote_code": True,
    },
    "esm_c_300": {"backend": "esm", "esm_name": "esmc_300m"},
    "esm_c_600": {"backend": "esm", "esm_name": "esmc_600m"},
}

_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYX")


def sanitize_sequence(seq: str) -> str:
    """Uppercase, strip whitespace and map non-standard residues to X."""
    s = re.sub(r"\s+", "", str(seq).strip().upper())
    out = []
    for ch in s:
        if ch == "*":
            continue
        if ch in {"B", "J", "O", "U", "Z"}:
            out.append("X")
        elif "A" <= ch <= "Z":
            out.append(ch if ch in _ALLOWED else "X")
    return "".join(out)


def mean_pool_transformers(last_hidden, attention_mask) -> np.ndarray:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    sum_emb = torch.sum(last_hidden * mask, dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (sum_emb / sum_mask).detach().cpu().squeeze(0).float().numpy().astype(np.float32)


def extract_esmc_mean_embedding(logits_out, seq_len: int) -> np.ndarray:
    emb = getattr(logits_out, "embeddings", None)
    token_emb = emb if torch.is_tensor(emb) else (
        emb.sequence if hasattr(emb, "sequence") else emb["sequence"]
    )
    if token_emb.ndim == 3:
        token_emb = token_emb[0]
    # Drop BOS/EOS tokens if present.
    if token_emb.shape[0] == seq_len + 2:
        token_emb = token_emb[1:-1]
    elif token_emb.shape[0] == seq_len + 1:
        token_emb = token_emb[1:]
    # .float() before .numpy(): the ESM-C checkpoints are stored in bfloat16,
    # which numpy cannot represent, so on CPU the tensor arrives as bfloat16.
    return token_emb.mean(dim=0).detach().cpu().float().numpy().astype(np.float32)


# Long-running services (the web server) pay the model load on every request
# otherwise. Off by default so the CLI keeps its bounded memory use.
_MODEL_CACHE: dict = {}
CACHE_MODELS = os.environ.get("OUTCYTE3_CACHE_MODELS", "").lower() in {"1", "true", "yes"}


def load_backend(name: str, device):
    """Load a backend, reusing a cached instance when caching is enabled."""
    key = (name, str(device))
    if CACHE_MODELS and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    backend = _build_backend(name, device)
    if CACHE_MODELS:
        _MODEL_CACHE[key] = backend
    return backend


def _build_backend(name: str, device):
    cfg = CONFIG[name]
    if cfg["backend"] == "transformers":
        from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg["name"], trust_remote_code=cfg["tokenizer_trust_remote_code"]
        )
        model_cls = AutoModelForSeq2SeqLM if cfg["is_seq2seq"] else AutoModel
        model = model_cls.from_pretrained(
            cfg["name"], trust_remote_code=cfg["model_trust_remote_code"]
        )
        if cfg["is_seq2seq"]:
            model = model.encoder
        return model.to(device).eval(), tokenizer

    try:
        from esm.models.esmc import ESMC
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"Embedding model '{name}' requires the EvolutionaryScale 'esm' "
            "package (pip install 'esm>=3.0'). Note that the older 'fair-esm' "
            "package installs under the same import name and will not work."
        ) from exc
    # Pass the device through: without it ESMC loads onto CUDA whenever a GPU
    # exists and only then moves to the requested device, which allocates GPU
    # memory even for a CPU-only run.
    model = ESMC.from_pretrained(cfg["esm_name"], device=torch.device(device)).eval()
    if torch.device(device).type == "cpu":
        model = model.float()
    return model, None


def compute_embeddings(
    sequences: list[str],
    model_names: list[str],
    device: str | torch.device = "cpu",
    max_seq_len: int = MAX_SEQ_LEN,
    progress: bool = True,
) -> dict[str, np.ndarray]:
    """Compute mean-pooled embeddings for every sequence and model.

    Returns a mapping ``model_name -> array of shape (n_sequences, dim)``.
    Models are loaded one at a time and released again to bound memory use.
    """
    device = torch.device(device)
    seqs = [sanitize_sequence(s) for s in sequences]
    result: dict[str, np.ndarray] = {}

    for name in model_names:
        cfg = CONFIG[name]
        model, tokenizer = load_backend(name, device)
        vectors = []

        iterator = seqs
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(seqs, desc=f"  {name}", unit="prot", leave=False)
            except ImportError:
                pass

        for seq in iterator:
            with torch.no_grad():
                if cfg["backend"] == "transformers":
                    inputs = tokenizer(seq[:max_seq_len], return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    last_hidden = getattr(outputs, "last_hidden_state", None)
                    if last_hidden is None:
                        last_hidden = outputs[0]
                    vectors.append(mean_pool_transformers(last_hidden, inputs["attention_mask"]))
                else:
                    from esm.sdk.api import ESMProtein, LogitsConfig

                    tensor = model.encode(ESMProtein(sequence=seq)).to(device)
                    out = model.logits(tensor, LogitsConfig(sequence=True, return_embeddings=True))
                    vectors.append(extract_esmc_mean_embedding(out, len(seq)))

        result[name] = np.vstack(vectors)

        if not CACHE_MODELS:
            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return result
