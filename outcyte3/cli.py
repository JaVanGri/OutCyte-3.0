"""Command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .ensemble import VARIANTS, load_ensemble
from .fasta import read_fasta, filter_sequences
from .pipeline import run_sp_only, run_standard, run_ups_only

DESCRIPTION = """\
Predict unconventional protein secretion (UPS) from amino acid sequence.

Modes:
  standard  OutCyte-SP filter, then OutCyte 3.0 on the proteins it keeps
            (default). SP and TM proteins are reported as such; the rest are
            called UPS or intracellular at the calibrated threshold.
  ups       OutCyte 3.0 only. Use when the input already excludes proteins
            with a signal peptide or transmembrane domain.
  sp        OutCyte-SP only. Needs no protein language model and runs on CPU.
"""

EPILOG = """\
The 'full' ensemble includes Ankh and is therefore covered by CC BY-NC-SA 4.0
(non-commercial use only). The 'open' ensemble omits Ankh and is MIT licensed.
See the README for a side-by-side comparison of their accuracy.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="outcyte3",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Path to the input FASTA file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output CSV path (default: <input>_outcyte3.csv next to the input)",
    )
    parser.add_argument(
        "--mode", choices=["standard", "ups", "sp"], default="standard",
        help="Prediction mode (default: standard)",
    )
    parser.add_argument(
        "--model", choices=list(VARIANTS), default="full",
        help="Which ensemble to use (default: full, the model reported in the manuscript)",
    )
    parser.add_argument(
        "--no-ankh", action="store_const", const="open", dest="model",
        help="Shorthand for --model open (the MIT licensed ensemble)",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="standard mode only: retained for compatibility. It is now always "
             "on -- the language model only ever runs on the SP/TM-filtered "
             "candidate proteins.",
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default=None,
        help="Compute device (default: cuda if available, else cpu)",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Override the calibrated decision threshold (not recommended)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    parser.add_argument("--version", action="version", version=f"OutCyte {__version__}")
    return parser


def _resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# Excel and LibreOffice evaluate a cell whose text begins with one of these, so a
# FASTA header like "=cmd|..." would run when the written CSV is opened. No
# ordinary accession starts with one of them.
_FORMULA_LEAD = frozenset("=+-@\t\r")


def _csv_safe(entries):
    """Prefix formula-triggering identifiers with an apostrophe.

    The apostrophe makes the spreadsheet read the cell as literal text; it is a
    display artefact, not part of the value. Identifiers that cannot trigger a
    formula are written through unchanged. This is applied here, at the point of
    writing, so ``run_standard`` and friends keep returning untouched identifiers
    to callers using the package as a library.
    """
    return ["'" + e if e[:1] in _FORMULA_LEAD else e for e in entries.astype(str)]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))

    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1
    if args.fast and args.mode != "standard":
        print(f"error: --fast is only meaningful in standard mode, not in {args.mode} mode",
              file=sys.stderr)
        return 1

    try:
        df = read_fasta(args.input)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    df, skipped = filter_sequences(df)
    for reason in skipped:
        log(f"  skipped {reason}")
    if skipped:
        log(f"Skipped {len(skipped)} sequence(s) outside the supported range.")
    if df.empty:
        print("error: no usable sequences remain after filtering", file=sys.stderr)
        return 1

    log(f"Read {len(df)} sequence(s) from {args.input}")

    if args.mode == "sp":
        log("Mode: sp (OutCyte-SP only)")
        results = run_sp_only(df)
    else:
        ensemble = load_ensemble(args.model)
        if args.threshold is not None:
            log(f"Overriding calibrated threshold {ensemble.threshold:.3f} -> {args.threshold:.3f}")
            ensemble.threshold = args.threshold

        device = _resolve_device(args.device)
        log(f"Mode: {args.mode}  |  Ensemble: {ensemble.label}")
        log(f"Threshold: {ensemble.threshold:.3f}  |  Device: {device}")
        if ensemble.restricted:
            log(f"NOTE: {ensemble.licence}")
            log("      Use --no-ankh for the MIT licensed ensemble.")

        if args.mode == "ups":
            results = run_ups_only(df, ensemble, device=device, progress=not args.quiet)
        else:
            results = run_standard(df, ensemble, device=device, fast=args.fast,
                                   progress=not args.quiet)

    output = args.output or args.input.with_name(f"{args.input.stem}_outcyte3.csv")
    results["Entry"] = _csv_safe(results["Entry"])
    results.to_csv(output, index=False)

    counts = results["prediction"].value_counts()
    log("\nPredicted classes:")
    for label, count in counts.items():
        log(f"  {label:16s} {count}")
    log(f"\nResults written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
