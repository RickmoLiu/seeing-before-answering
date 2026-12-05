# ScienceQA protocol and audit

## Layer labels and native selection

Reference files and Figure 2 preserve the paper's axis labels.

| Backend | Label | State returned by the tested wrapper |
|---|---|---|
| SigLIP | 1 | Input embedding state |
| SigLIP | 2 through 27 | Encoder block 1 through 26 |
| CLIP | 1 through 24 | Encoder block 1 through 24 |

The LLaVA-NeXT SigLIP loader removes block 27 of the original tower.
It exposes 27 hidden states including the input state. The study indexed
them from the end and assigned paper labels 1 through 27. The native wrapper
takes the last retained state (paper label 27). The dashed line at 26 is
the study's forced penultimate-state comparator. The historical improvement
from label 26 to 27 does **not** establish an improvement over native
generation. There is no measurement of the original block 27 in this scan.

For Video-LLaVA, the native CLIP default is block 23 with CLS removed.
The historical projector replacement passed all tokens, including CLS.
The profiling script also defaults to averaging all tokens. Use
`--exclude-cls` in both stages to study patch-only features. In either
backend, `evaluate --layers 0` runs native generation without an override.

## Sampling and historical GW

Sample IDs refer to zero-based rows after filtering. Each seed 2026 through
2030 selects 100 rows without replacement. SigLIP uses pandas-compatible
RandomState sampling and CLIP uses default_rng. The same seed does not
imply the same IDs across models. The local unfiltered validation parquet
had SHA-256 a3a20e2c6b9adf908aca3f1613f092b84856a248890194a1c7d66ea747a33e33.
Other serializations may have different file hashes. The loader checks
question and option order, not image bytes or labels.

In the historical SigLIP visual cache the saved IDs were reset to 0..99
after random sampling. The historical text code used these local positions
to index the dataset. All five archived text caches contain the first 100
questions. Thus historical GW compares sampled images to a fixed text set.
It is not a matched-sample analysis. The new runner takes image and text
from the same row. New GW results should be reported separately. GW
optimizes a coupling and does not impose identity correspondence.

The reference figures were reconstructed from the original per-seed VDE
and GW tables and full evaluation counts. SigLIP label 27 is 1781/2004
(88.87% to two decimals). The paper prints 88.90%. No accuracy values
are adjusted to match printed percentages. Raw prompts, images, checkpoints
and historical embedding caches are excluded.

## Definitions

For each image, mean-pool the visual tokens before projection and separately
after token-wise projection. Center across images, normalize each row, then
trace-normalize the Gram matrix. VDE is its spectral Shannon entropy in nats
divided by log(min(N,D)). Numerical safeguards floor the row norm and
eigenvalues at 1e-12. Rankings use the mean across seeds for each stage,
without access to accuracy. The retrieval table counts any tied best label
as a hit and resolves VDE ties by ascending label.

Text extraction uses the penultimate hidden state at the final token of
an unpadded, question-and-options prompt. SigLIP uses the Qwen conversation
template, including its assistant prefix. CLIP uses the plain question and
choices. Neither includes the correct answer. GW uses angular distances,
off-diagonal median scale matching, uniform marginals and absolute loss.
The finite conditional-gradient solver uses uniform initialization and
at most 10 (SigLIP) or 20 (CLIP) iterations. It does not certify a global
minimum. GW is a diagnostic, independent of VDE retrieval.

Bands show sample standard deviation across seeds. Both GW means and bands
use a common divisor per model, the maximum of the two mean curves.
Correlations use the layer-wise means. R squared is computed by linear
regression with an intercept on those same layers. Adjacent layers are
dependent, so nominal p-values are descriptive.

Evaluation uses greedy generation with at most eight tokens. The legacy
parser attempts a standalone option letter and falls back to an initial
letter. It can accept ambiguous prose. Check the saved raw outputs.
Parse failures count as incorrect. Image or model errors abort the run.

## Validation and attribution

Local tests covered both GPU backends, with four sampled images and two
evaluation examples per setting. Four SigLIP pre-projector embeddings at
labels 1, 26 and 27 matched historical samples within 5e-7 absolute error.
CLIP label 24 had cosine similarity 0.9975 to 0.9992 on four samples,
without exact numerical agreement. The full scans have not been rerun
with the refactored code. Checkpoint revisions are not pinned.

Matrix entropy follows Skean et al., *Layer by Layer* (ICML 2025).
The GW objective follows Li et al., *Rethinking Model Selection in VLM
Through the Lens of Gromov-Wasserstein* (CVPR 2026).
