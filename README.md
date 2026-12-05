# Seeing Before Answering

**Training-Free Visual Layer Profiling for Vision-Language Models**

Can a small set of unlabeled images tell us which vision layers are worth
testing before the model generates an answer?

This release covers ScienceQA with LLaVA-Video-7B-Qwen2 (SigLIP) and
Video-LLaVA-7B-hf (CLIP). It includes the historical measurements behind
Figure 2 and the ScienceQA entries of Tables 1 and 3, plus a separate pipeline
for new measurements. The remaining six tasks are documented with paper
figures and [reported results](RESULTS.md). Runnable code covers ScienceQA only.

## What the paper contributes

1. **A training-free way to shortlist visual layers.** We adapt matrix-based
   dataset entropy to a frozen VLM. For each layer we compute Visual Dataset
   Entropy (VDE) across pooled image representations and rank the layers
   without using answers, training a probe or updating weights.
2. **A comparison across the projector.** We measure diversity before
   projection and after projecting each token. Separately, Gromov-Wasserstein
   (GW) measures how closely visual and question-side relationships agree.
   Pre- and post-projector VDE yield independent rankings. GW is a diagnostic
   and does not enter either ranking.
3. **An empirical test of when profiling works.** The paper compares two
   frozen VLMs across five image tasks and two video tasks. Top-3 retrieval
   is more consistent for LLaVA-Video. On Video-LLaVA, high VDE can identify
   a promising region while missing the best layer. The release below covers
   the ScienceQA case study.

![Figure 1. Visual tokens are pooled before and after projection. VDE measures diversity at each stage. GW compares each visual matrix with question embeddings.](assets/framework.png)

*Figure 1 from the paper. VDE needs only visual inputs. GW additionally
uses a text-only forward pass and the final valid token of the penultimate
LLM layer. The curves in this diagram are schematic.*

## ScienceQA results

VDE is averaged over five seeds of 100 images each. Accuracy uses 2,004
closed-choice validation examples per scanned position. Both VDE rankings
select the best measured position for each model on this task.

| Model | VDE-pre Top-3 | VDE-post Top-3 | Best paper label | Correct / total | Accuracy |
|---|---|---|---:|---:|---:|
| LLaVA-Video | 27, 26, 25 | 27, 26, 20 | 27 | 1,781 / 2,004 | 88.87% |
| Video-LLaVA | 23, 24, 22 | 23, 21, 22 | 23 | 1,195 / 2,004 | 59.63% |

![Figure 2. ScienceQA accuracy and normalized VDE above, historical GW below, for LLaVA-Video on the left and Video-LLaVA on the right.](assets/scienceqa.png)

*[Figure 2, vector PDF](assets/scienceqa.pdf). Bands show one sample standard
deviation across seeds. Boxes report Pearson r, Spearman ρ and linear-fit R²
against accuracy across layer positions. VDE-pre has r = 0.85 for
LLaVA-Video and r = 0.63 for Video-LLaVA.*

**Important interpretation notes** ([full protocol](PROTOCOL.md))

- In the tested SigLIP wrapper, label 27 is retained block 26 and the
  native output. The dashed line at label 26 marks the paper comparator.
  These results do not demonstrate a gain over native LLaVA-Video.
- The archived SigLIP GW curves use the first 100 questions for every seed.
  New runs use the sampled images' own questions. This affects GW only.
- Historical Video-LLaVA forced-layer runs included CLS. Native image
  inference drops CLS. The runner supports both conventions.

## Beyond ScienceQA

ScienceQA provides a case where both rankings select the best measured
position. The other benchmarks test two harder questions. Does that
agreement persist across tasks? Can profiling detect a shift away from
the last visual state?

The figures below are reproduced from the paper. They retain the paper's
layer labels and default markers. See the [per-task tables and source
notes](RESULTS.md) for scan coverage, sample sizes and discrepancies.

### Image tasks

![Figure 3. VDE before projection, VDE after projection and accuracy across five image tasks. Video-LLaVA is above LLaVA-Video.](assets/image-tasks.png)

*Figure 3.* Read each row from left to right. For LLaVA-Video, VDE-pre
peaks at label 27 on all five tasks. This agrees with accuracy, although
always choosing the last position would do equally well here. CV-Bench 3D
shows why the two VDE curves matter. After projection the peak moves to
19, where accuracy is 75.92%, compared with 83.17% at 27. For Video-LLaVA,
the upper layers often have similar VDE. On MMStar, both rankings miss
the best position, but their first choice is only 0.60 percentage points
below it.

### Video tasks

![Figure 4. Action Recognition accuracy and VDE above, GW below. LLaVA-Video is on the left and Video-LLaVA on the right.](assets/action.png)

*Figure 4. HD-EPIC Action Recognition.* The paper reports the highest
accuracy at 25 for LLaVA-Video and 22 for Video-LLaVA. GW is already low
across several positions with different accuracies. A low value alone
does not identify the peak. The archived Action rankings and evaluation
counts differ from the manuscript, so exact retrieval claims for this
task remain provisional.

![Figure 5. Gaze Estimation accuracy and five-seed VDE profiles for the two models over the scanned upper layers.](assets/gaze.png)

*Figure 5. HD-EPIC Gaze Estimation.* LLaVA-Video peaks at 23 (57.70%),
which VDE-pre ranks first. Video-LLaVA peaks at 21 (37.00%), while both
VDE signals rank 19 first (26.50%). VDE-post includes 21 in its Top-3.
Here, testing the shortlist matters much more than on MMStar.

Across these tasks, the practical distinction is between **finding
promising layers** and **identifying the single best layer**. A short
downstream check can resolve close candidates. GW adds context about
cross-modal geometry without deciding their order.

## Repository guide

| File or directory | Purpose |
|---|---|
| [models.py](models.py) | Frozen vision towers, projectors, language features and generation |
| [scienceqa.py](scienceqa.py) | Data checks, sampling, prompts and option parsing |
| [metrics.py](metrics.py) | Standalone matrix entropy and approximate L1 GW |
| [run.py](run.py) | Profiling and downstream evaluation |
| [reference/](reference/) | Archived per-seed metrics, layer counts and reconstructed image IDs |
| [report.py](report.py) | Figure 2, correlations and Top-3 retrieval |
| [test_core.py](test_core.py) | CPU tests for metrics, sampling, parsing and reference rankings |

## Rebuild Figure 2 without checkpoints or a GPU

From the repository root in a Python 3.10 environment, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python report.py
```

The report writes a vector PDF, PNG, correlations and retrieval.csv under
`outputs/figure2/`. It reads the per-seed profiles and per-layer counts in
`reference/`. These reproduce archived measurements. They are not a new
evaluation. The visual ID lists were reconstructed using the original samplers.

## Run on raw ScienceQA images

Provide the image validation parquet from ScienceQA or the corresponding
closed-choice subset. The reference validation file contained 2,097 rows.
Filtering `task == "closed choice"` in source order yields 2,004. Required
fields are image, task, question, choices and answer (zero-based).
The loader verifies the ordered questions/options before sampling.
See [ScienceQA](https://scienceqa.github.io/) for dataset access.
Download the checkpoints separately and respect their upstream licenses.

Use separate CUDA environments. The following versions were used for local
smoke tests. Install the common requirements above in each environment.

| Backend | Checkpoint | Torch | Transformers | Accelerate |
|---|---|---|---|---|
| clip | [LanguageBind/Video-LLaVA-7B-hf](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf) | 2.0.1 | 4.41.2 | 0.21.0 |
| siglip | [lmms-lab/LLaVA-Video-7B-Qwen2](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2) | 2.5.1+cu124 | 4.43.4 | 1.10.1 |

Install the appropriate CUDA build of Torch, matching torchvision and the
listed Transformers and Accelerate versions. SigLIP also needs the
[LLaVA-NeXT package](https://github.com/LLaVA-VL/LLaVA-NeXT/tree/b42941ceba259d5df18f8df8193a3897296a0449)
with its runtime dependencies and the corresponding SigLIP tower.
These are tested runtime versions, not a clean-install lock file.

Replace uppercase path placeholders below with local paths. Each run requires
a new output directory. Smoke mode profiles four sampled images with GW and
evaluates two examples at three forced labels and the native setting.

```sh
python run.py smoke clip --checkpoint CLIP_VLM --parquet VALIDATION.parquet --out outputs/test-clip
python run.py smoke siglip --checkpoint SIGLIP_VLM --tower SIGLIP_TOWER --parquet VALIDATION.parquet --out outputs/test-siglip
```

## Full protocol

```sh
python run.py profile clip --checkpoint CLIP_VLM --parquet VALIDATION.parquet --out outputs/new/clip --gw
python run.py profile siglip --checkpoint SIGLIP_VLM --tower SIGLIP_TOWER --parquet VALIDATION.parquet --out outputs/new/siglip --gw
python run.py evaluate clip --checkpoint CLIP_VLM --parquet VALIDATION.parquet --out outputs/eval/clip
python run.py evaluate siglip --checkpoint SIGLIP_VLM --tower SIGLIP_TOWER --parquet VALIDATION.parquet --out outputs/eval/siglip
python report.py --source outputs/new --evaluation outputs/eval --out outputs/new-figure
```

Omit `--gw` for visual profiling without a language forward pass. Profiling
saves per-seed NPZ matrices with shared sample IDs and prints independent
Top-3 rankings. Full evaluation uses 2,004 examples per label. For a small
run, add `--layers 23 24 --limit 20` to evaluate. Label 0 selects native
generation only. The full figure requires both complete scans and GW.
Do not mix token policies between profile and evaluation.

The metrics are usable independently via `metrics.vde(Z)` (raw, normalized)
and `metrics.gw(Z, U)` (approximate L1 objective). Each row is one sample.
The GPU GW solver uses fourth-order temporary storage and is intended for
small sets of up to 100 samples.
