<img src="logo.svg" alt="OutCyte" style="width:100%">

# OutCyte 3.0

Prediction of **unconventional protein secretion (UPS)** from amino acid sequence.
FASTA in, CSV out.

OutCyte-SP first estimates whether a protein carries a signal peptide or a
transmembrane domain; the OutCyte 3.0 ensemble (logistic regression on
mean-pooled protein language model embeddings) then classifies the rest as
unconventionally secreted or intracellular.

For a few sequences and no installation there is a hosted version at
[outcyte.proteome.hhu.de](https://outcyte.proteome.hhu.de): upload a FASTA, get a
CSV back. It runs the `full` ensemble (so, like that ensemble, it is for
non-commercial use only) and caps submissions at 50 sequences, so anything larger
belongs here.

Code and data to reproduce the manuscript are deposited separately at
[doi:10.5281/zenodo.21455774](https://doi.org/10.5281/zenodo.21455774).

## Install

Needs Python 3.10–3.13. The conda route pins it for you:

```bash
git clone https://github.com/JaVanGri/OutCyte-3.0.git
cd OutCyte-3.0
conda env create -f environment.yml
conda activate outcyte3
pip install .
```

Into an existing environment instead: `pip install .`, which refuses to install
on an unsupported Python rather than failing later.

Language models download automatically on first use (~4 GB, cached). GPU optional.

> If installation fails on `torchtext`: `esm` declares it (and `torchvision`) as
> a dependency but never imports either. Installing with
> `pip install --no-deps esm` and then the remaining requirements works around it.

## Use

```bash
outcyte3 example/example.fasta                 # writes example_outcyte3.csv
outcyte3 proteins.fasta --mode ups --device cuda
outcyte3 proteome.fasta --no-ankh -o results.csv
```

| Mode | Runs | Use when |
|---|---|---|
| `standard` *(default)* | OutCyte-SP → OutCyte 3.0 | arbitrary proteins, full four-way classification |
| `ups` | OutCyte 3.0 only | input already excludes SP/TM proteins (the manuscript setting) |
| `sp` | OutCyte-SP only | you only need SP/TM scores; CPU, seconds |

| Option | |
|---|---|
| `-o`, `--output` | output CSV path (default: `<input>_outcyte3.csv` next to the input) |
| `--model full` / `open`, `--no-ankh` | which ensemble to use (see below) |
| `--device cpu` / `cuda` | default: `cuda` if available |
| `--threshold` | override the calibrated cutoff (not recommended) |
| `-q`, `--quiet` | no progress output |

In `standard` mode the language model only ever runs on the proteins OutCyte-SP
keeps, so a proteome costs no more than its non-SP/TM fraction. (`--fast` used to
request this and is still accepted, but is now a no-op.)

Sequences shorter than 20 or longer than 2700 residues, and sequences containing
characters outside the amino acid alphabet, are outside the calibrated range and
are skipped with a note on stderr.

> **`ups` mode expects pre-filtered input.** OutCyte 3.0 was trained only on
> proteins without signal peptide or transmembrane domain, so it cannot
> recognise one. Run on unfiltered sequences it scores albumin and insulin
> above 0.8: confidently wrong. Use `standard` unless you have already
> excluded SP/TM proteins yourself.

## Output

One CSV row per input sequence. The columns depend on the mode.

`standard`:

| Column | Meaning |
|---|---|
| `Entry` | the FASTA header |
| `transmembrane`, `signal_peptide`, `candidate` | OutCyte-SP probabilities; these three sum to 1. `candidate` is P(neither SP nor TM) |
| `ups_score` | OutCyte 3.0 probability of UPS, **conditional** on being neither SP nor TM. Empty for proteins called SP or TM |
| `threshold` | the calibrated cutoff this row was decided at. Empty for SP/TM rows |
| `prediction` | `transmembrane`, `signal_peptide`, `ups` or `intracellular` |

`prediction` is a hard filter followed by a threshold, not one four-way argmax:

```
argmax(transmembrane, signal_peptide, candidate)
  ├─ transmembrane / signal_peptide  → final, never relabelled as UPS
  └─ candidate                       → ups if ups_score >= threshold, else intracellular
```

So SP and TM proteins are settled by OutCyte-SP alone and never reach the
language model. `ups_score` is what the decision threshold was calibrated on,
so it is the value to compare against the manuscript, and the CSV carries the
`threshold` next to it so the call can be reproduced from the file alone.

`ups`: `Entry`, `ups_score`, `intracellular` (`= 1 - ups_score`), `threshold`,
`prediction` (`ups` or `intracellular`).

`sp`: `Entry`, `transmembrane`, `signal_peptide`, `intracellular`, `prediction`,
the last one from OutCyte-SP by argmax over those three.

## Ensembles

| | `--model full` *(default)* | `--model open` / `--no-ankh` |
|---|---|---|
| Language models | ESM-2, Ankh, ESM-C 300M, ESM-C 600M | ESM-2, ESM-C 300M, ESM-C 600M |
| Licence | **CC BY-NC-SA 4.0**, non-commercial only | **MIT** |
| Threshold | 0.540 | 0.586 |
| Holdout AUPRC | 0.9012 | 0.9060 |
| Holdout AUROC | 0.9214 | 0.9206 |
| Holdout MCC | 0.7910 | 0.7629 |
| Holdout TP/TN/FP/FN | 33 / 57 / 7 / 3 | 31 / 58 / 6 / 5 |
| Literature UPS | 16 / 18 | 15 / 18 |

`full` is the model reported in the manuscript. Ranking quality is essentially
unchanged without Ankh, but the calibrated operating point is more conservative.
Use `--model open` if the NonCommercial restriction is a problem; it applies at
runtime, since `--model full` executes Ankh.

## Licence

Code: **MIT** (`LICENSE`). Bundled and downloaded model weights carry their own
terms; see `THIRD-PARTY-LICENSES.md`. OutCyte-SP, ESM-2 and ESM-C are MIT;
Ankh is CC BY-NC-SA 4.0.

## Citation

Manuscript in preparation. Please cite the Zenodo deposit
([doi:10.5281/zenodo.21455774](https://doi.org/10.5281/zenodo.21455774)) and the
language models you used.
