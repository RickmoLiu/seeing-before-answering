# Additional benchmarks

[Figures 3–5 and discussion](README.md#beyond-scienceqa) · [ScienceQA](README.md#scienceqa-results)

The tables transcribe Table 3 of *Seeing Before Answering*. They preserve
the manuscript's values, including unresolved discrepancies below. They
are paper-reported results only. Pre and post rank VDE independently in
descending order. A hit means the best reported label appears in that
Top-3. Top-1 accuracy is the accuracy at the first listed label.

## LLaVA-Video (SigLIP)

| Task | Pre Top-3 | Post Top-3 | Top-1 acc. pre / post (%) | Best label (acc. %) | Hit pre / post |
|---|---|---|---|---|---|
| POPE-Adv. | 27, 26, 25 | 27, 26, 25 | 87.00 / 87.00 | 27 (87.00) | Yes / Yes |
| CV-Bench 2D | 27, 26, 25 | 27, 26, 25 | 70.20 / 70.20 | 27 (70.20) | Yes / Yes |
| CV-Bench 3D | 27, 25, 26 | 19, 18, 20 | 83.17 / 75.92 | 27 (83.17) | Yes / No |
| MMStar | 27, 26, 25 | 26, 24, 23 | 58.07 / 57.20 | 27 (58.07) | Yes / No |
| HD-EPIC Action | 25, 24, 23 | 25, 24, 26 | 61.00 / 61.00 | 25 (61.00) | Yes / Yes |
| HD-EPIC Gaze | 23, 24, 25 | 25, 24, 26 | 57.70 / 57.40 | 23 (57.70) | Yes / No |

## Video-LLaVA (CLIP)

| Task | Pre Top-3 | Post Top-3 | Top-1 acc. pre / post (%) | Best label (acc. %) | Hit pre / post |
|---|---|---|---|---|---|
| POPE-Adv. | 19, 23, 20 | 23, 19, 17 | 76.80 / 79.80 | 22 (80.53) | No / No |
| CV-Bench 2D | 23, 19, 21 | 23, 22, 19 | 49.86 / 49.86 | 20 (53.20) | No / No |
| CV-Bench 3D | 20, 21, 19 | 21, 19, 22 | 58.08 / 58.83 | 21 (58.83) | Yes / Yes |
| MMStar | 23, 19, 24 | 23, 19, 22 | 32.40 / 32.40 | 21 (33.00) | No / No |
| HD-EPIC Action | 20, 19, 21 | 19, 18, 17 | 32.50 / 28.50 | 22 (33.50) | No / No |
| HD-EPIC Gaze | 19, 20, 18 | 19, 20, 21 | 26.50 / 26.50 | 21 (37.00) | No / Yes |

## Reading the results

- **POPE-Adversarial** tests object hallucination. Video-LLaVA's best
  reported label, 22, is absent from both shortlists. Mixed evaluation
  sizes limit comparisons of small accuracy differences.
- **CV-Bench** separates 2D counting and spatial relations from 3D depth
  and distance. Video-LLaVA misses label 20 on 2D, yet both lists cover
  21 on 3D. On 3D, switching from pre to post improves the first choice
  for Video-LLaVA and worsens it for LLaVA-Video.
- **MMStar** also shows that missing the exact best label can have a small
  accuracy cost. For LLaVA-Video, post selects 26 and trails 27 by 0.87
  percentage points.
- **HD-EPIC** shifts the best measured position across tasks even within
  the same model. On Gaze, Video-LLaVA's post shortlist contains the best
  label despite a 10.50-point gap at its first choice. A Top-3 hit does
  not imply that the top-ranked layer is safe to use without validation.

## Scope and source notes

| Task | Evaluation set size in Table 2 | Profiling budget in Figures 3–5 |
|---|---:|---|
| POPE-Adversarial | 3,000 | 5 seeds × 100 |
| CV-Bench 2D | 1,438 | 5 seeds × 100 |
| CV-Bench 3D | 1,200 | 5 seeds × 100 |
| MMStar | 1,500 | 5 seeds × 100 |
| HD-EPIC Action | 500 | 1 seed × 50 |
| HD-EPIC Gaze | 1,000 | 5 seeds × 100, upper positions only |

The video protocols use 16 frames for LLaVA-Video and 8 for Video-LLaVA.
GW is shown for Action with question and options. Gaze reports VDE only.

- Some accuracy scans are sparse. Lines connecting points do not establish
  measurements at intervening positions. “Best” is limited to evaluated
  positions. Labels and dashed markers follow the manuscript. See the
  [ScienceQA wrapper audit](PROTOCOL.md) before interpreting them as
  physical block indices or native defaults.
- POPE archives contain 500-row scans, selected 3,000-row measurements
  and estimated curves. LLaVA-Video's verified full-set counts at 26 and
  27 are 2,573 and 2,607 (85.77% and 86.90%). Table 1 gives 86.60% and
  87.00%. The whole curve cannot be treated as verified on 3,000 rows.
- The archived LLaVA-Video CV-Bench 3D figure source uses 50 examples
  per seed.
- Action has a 500-example pool, while the archived plotting script uses
  first-200 results and lab-supplied values. It gives 33.00% at Video-LLaVA
  label 22. The archived LLaVA-Video post ranking among plotted positions
  is 27, 18, 14, which misses label 25. These differences affect the
  reported hit and preclude a verified aggregate hit rate.
- The archived Video-LLaVA Gaze pre shortlist is 19, 20, 21 in an earlier
  results lookup, changing its hit relative to Table 3. The discrepancy
  remains unresolved.
