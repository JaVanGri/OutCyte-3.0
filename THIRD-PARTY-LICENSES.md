OutCyte 3.0 -- third-party components
=====================================

The code in this repository is MIT licensed (see LICENSE). It bundles and, at
runtime, downloads components with their own terms. This file summarises them.


Bundled in this repository
--------------------------

OutCyte-SP model weights  --  outcyte3/models/parameter_sp/
    MIT License, Copyright (c) 2021 Linlin Zhao.
    Full text in outcyte3/models/LICENSE.outcyte-sp.
    Originally published as part of OutCyte
    (https://github.com/linlinzhao/outcyte) and carried forward through
    OutCyte 2.0 (https://github.com/JaVanGri/OutCyte-2.0).

OutCyte 3.0 ensembles  --  outcyte3/models/final_ensemble*.joblib
    Logistic regression coefficients trained by the authors.
    final_ensemble_no_ankh.joblib  ("open"): trained on MIT licensed
        embeddings only; released under MIT.
    final_ensemble.joblib  ("full"): includes a component trained on Ankh
        embeddings; released under CC BY-NC-SA 4.0 (see below).


Downloaded at runtime
---------------------

ESM-2 (facebook/esm2_t30_150M_UR50D)          MIT License
ESM-C 300M / 600M (esmc_300m, esmc_600m)      MIT License
Ankh-base (ElnaggarLab/ankh-base)             CC BY-NC-SA 4.0


The Ankh restriction
--------------------

Ankh is released by its authors under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International licence. Running
OutCyte 3.0 with --model full downloads and executes Ankh, so that invocation
is limited to non-commercial use. This restriction comes from Ankh's own terms
and cannot be waived by the authors of OutCyte.

It is legally unsettled whether the outputs of a model -- here, mean-pooled
embeddings -- constitute adapted material under CC BY-NC-SA. We treat them as
if they do, which is the conservative reading.

--model open avoids Ankh entirely and is unencumbered. Its accuracy is
comparable; see the comparison table in README.md.


Data
----

Sequence data used for training derive from UniProtKB, available under
CC BY 4.0. Please attribute UniProt when reporting results.
