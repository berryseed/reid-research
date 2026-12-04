# Iteration 3: plan and pre-registration

Written 2026-12-01, **before** any iteration-3 result. Hypotheses and decision rules below are fixed now; changes
after a result are added as dated amendments, never edited in place.

## 0. Starting point (from iterations 1-2)

- `sp_mixed` (one ViT-S, two passes per step: full and a random cheap budget, both supervised with CE + triplet
  through a shared classifier, plus `1 − cos(e_cheap, stopgrad(e_full))`) beats single-pass multi-resolution
  augmentation at exactly equal training time (+1.05 to +1.26 test mAP at every resolution) and ViT-Tiny at equal
  query GFLOPs (+1.24). It is 0.5 below the 120-epoch baseline and 1.2 below the 216-epoch baseline at full cost,
  and ties the frozen-gallery student.
- Already known about its components (earlier evidence, reused, not rerun):
  - budget mixing: resolution-only and merge-only specialists transfer only partly; mixing both is best at every
    resolution (iteration 1, `runs/sp_{lowres,merge_r,mixed}_s*`);
  - per-budget BatchNorm statistics are not the cause of the full-cost deficit (`runs/tbsd_bnns_s*`);
  - alignment added about 1.4 mAP on the older 3-stage token schedule (`runs/tbsd_nosd_s*`), never on `sp_mixed`;
  - separate weights (frozen-gallery student) tie `sp_mixed` (`runs/fg_mixed_s*`).
- Never isolated: alignment on `sp_mixed`, the cheap branch's own supervision, stop-gradient placement, gradient
  interaction between the passes.

## 1. Protocol (fixes iteration 2's weak validation)

1. **Market-1501 is now a development dataset, all of it.** Its test split was inspected in iterations 1-2, so
   it is no longer a clean confirmation set. Mechanism and design work uses Market-1501's full test protocol
   (750 identities, 3,368 queries, 15,913 gallery images, mAP about 84). That is a much larger and less
   ceiling-bound development benchmark than iteration 2's validation split (150 identities, mAP about 93), which
   mis-ranked three sub-1-mAP choices.
2. **Confirmation happens on a second dataset whose test split nobody has looked at.** Only configurations fixed
   in advance (this document or a dated amendment) are run on it, and its test split is evaluated once per
   configuration. If no second dataset becomes available, every iteration-3 conclusion is labelled
   development-only.
3. **Statistics.** Per-query AP differences, paired on the same queries. Uncertainty from a **hierarchical
   bootstrap**: resample seeds within each method, then resample query **identities** (cluster bootstrap; all
   queries of a person stay together), 10,000 replicates, 95 % percentile interval of the mAP difference.
   Reported next to the iteration-1/2 noise ratios for continuity. A difference counts as an effect only if its
   interval excludes 0; "tie" means the interval contains 0 (not proof of equality).
4. **Calibration data** (CALM-style experiments) are drawn from queries never used to report that experiment's
   numbers, split by identity, so correlated images of one person cannot sit on both sides.
5. **Fair baselines**: same architecture, equal training GPU-hours where training cost differs, same query
   budgets, same full-cost gallery. Latency, throughput and gallery indexing cost are reported where they differ.

## 2. Mechanism ablations of `sp_mixed` (Market-1501 development, 3 seeds each)

All runs: ViT-S/16 (ImageNet-pretrained, timm `vit_small_patch16_224` at 256x128), 751 training identities,
12,936 images, PK sampling P = 16 x K = 4 (batch 64), 120 epochs x 202 steps = 24,240 iterations, SGD momentum 0.9,
lr 0.008 with 5 warm-up epochs then cosine, weight decay 1e-4, label smoothing 0.1, triplet margin 0.3, AMP.
Cheap budget per step: resolution {224x112, 192x96, 160x80, 128x64} or ToMe-style merging r in {3, 5, 7, 9, 11},
chosen at random. Test evaluated once after training (`iter2_embed.py --split test`). Gradient cosines logged
every 50 steps (`--grad-cos-every 50`; observation only, verified to leave training unchanged up to GPU
nondeterminism). Outputs: `runs3/`.

| Run | Change from `sp_mixed` | Isolates |
| --- | --- | --- |
| `i3_sp_s0` | none (1 seed, with gradient logging) | reference gradient dynamics; repeat-run noise at a fixed seed |
| `i3_nosd_s{0,1,2}` | alignment weight 0 | alignment |
| `i3_alignonly_s{0,1,2}` | cheap pass has no CE / triplet (alignment only) | the cheap pass's own supervision |
| `i3_nosg_s{0,1,2}` | alignment gradient also enters the full pass | stop-gradient placement |

Reference for comparisons: iteration-1 `sp_mixed_s{0,1,2}`. Baselines already available: 120/216-epoch
single-pass, equal-time multi-resolution (`final_mres236`), frozen-gallery student.

**Pre-registered predictions** (budgets: full, 192x96, merge r = 11, 160x80, 128x64):

- **P1 (alignment).** `i3_nosd` is below `sp_mixed` at 128x64 (interval excludes 0) and not above it at full.
  If it ties at every cheap budget, alignment is not what makes `sp_mixed` work.
- **P2 (cheap supervision).** If the full-cost deficit comes from the cheap pass's identity gradients (iteration 1's
  conjecture), `i3_alignonly` is above `sp_mixed` at full. If "richer supervision" drives the cheap budgets,
  `i3_alignonly` is below `sp_mixed` at 128x64.
- **P3 (stop-gradient).** `i3_nosg` is below `sp_mixed` at full (the full embedding is pulled toward the cheap
  one). No prediction at cheap budgets.
- **P4 (gradient interaction).** The cosine between the full-pass and cheap-pass identity gradients falls during
  training. Correlational only; it can motivate, not prove, a gradient-surgery method.

Decision use: these runs explain; none is a candidate method. A method change is designed only from what they show.

## 3. Mechanism diagnostics on existing checkpoints (evaluation only)

For `base`, `base_e216`, `final_mres236`, `sp_mixed`, `fg_mixed`, specialists and the new ablations:
- **Discrimination vs compatibility.** Symmetric cheap-to-cheap mAP (cheap queries against a cheap gallery: no
  compatibility needed) next to asymmetric cheap-to-full mAP. If `sp_mixed`'s lead over multi-resolution
  augmentation is as large symmetrically, it has better cheap features, not just better compatibility.
- Full-to-full mAP (representation quality at full cost), drift, rank-relevant drift, AP-loss concentration.

## 4. Second dataset (priority 1, in parallel)

Survey access, native resolution, size and protocol of CUHK03-NP, MSMT17 and alternatives. Obtain only datasets
that are legitimately downloadable without a personal agreement. For anything needing registration, give the
exact official steps. Plan once a dataset is in hand: reproduce baseline, equal-time multi-resolution and
`sp_mixed` (3 seeds), plus a direct cross-dataset test of the Market-trained models without retraining.

## 5. Improvement and CALM directions (conditional on Sections 2-4)

Chosen only after the mechanism results, each with its own dated pre-registration. Candidates: gradient-interaction
fixes if P4 shows conflict, gallery-aware negatives (memory bank) if the hard-query analysis supports them,
calibrated fixed-budget versus adaptive policies at equal risk, and the calibration finding on the second dataset.

## Amendment A1 (2026-12-01, before any RandPerson result): second dataset and its hypotheses

**Access outcome.** MSMT17 needs a signed release agreement (academic use only, no redistribution, no images in
publications) e-mailed to the dataset owner; CUHK03's official pages are offline or blocked, and the only
working copies are third-party mirrors (not used); PRW's official Drive link now requires a Google sign-in.
All three need the user. The **RandPerson** subset (Wang, Liao, Shao 2020; Apache-2.0 licence, official Drive link
in the authors' README) was downloaded: `randperson_subset.tar.gz`, 1,449,114,372 bytes, SHA-256
9f2fdd841036f012536a7bc221f5aed644850ac88932c8a8b5f7e20c48c73d00. It is synthetic. It is used as an interim
generalisation test, not as a substitute for a real-world benchmark.

**Why it is a meaningful test.** Market-1501 crops are natively 128x64, so a 128x64 query loses almost nothing.
RandPerson crops vary: height median 178 px, 5th-95th percentile 87-510 px, 33 % at least 256 px (3,000-image
sample). Resolution reduction here discards real detail.

**Protocol** (`make_randperson_split.py`, `runs3/randperson_split.json`; seed 20261201): identity-disjoint TRAIN
800 identities (13,239 images), DEV 1,000, CONFIRM 1,000, CALIB 1,000, reserve 4,200; 2 queries per test identity
from 2 cameras; 19 (scene, camera) pairs act as cameras; same-identity same-camera matches ignored. DEV is for
diagnostics. CONFIRM is evaluated once per configuration listed here. Calibration experiments calibrate on CALIB
queries and evaluate on CONFIRM queries against one shared gallery (`calconf` root), so no identity is on both
sides.

**Runs (fixed now, 3 seeds each, recipes exactly as on Market-1501, trained on TRAIN only):** single-pass baseline
120 epochs (`rp_base`), equal-time multi-resolution 236 epochs (`rp_mres236`), `sp_mixed` 120 epochs
(`rp_sp`). Training GPU-hours are measured and reported; if `rp_mres236` and `rp_sp` differ by more than 15 % in
mean GPU-hours, that is stated next to every comparison.

**Hypotheses, judged on CONFIRM with the hierarchical bootstrap (Section 1.3):**
- **G1.** `rp_sp` beats `rp_mres236` at 128x64 and under merging (interval excludes 0), as on Market-1501.
- **G2.** Resolution costs more here: `rp_sp`'s full-minus-128x64 mAP gap is larger than its Market-1501 gap
  (2.45), and per-query AP loss at 128x64 increases with the query's native height (Spearman correlation > 0,
  bootstrap interval excludes 0).
- **G3.** Compatibility training concentrates AP loss: the share of total 128x64 AP loss in the worst 10 % of
  queries is higher for `rp_sp` than for `rp_base`.
- **G4.** CALM calibration (top-1 consistency, delta 0.05, epsilon 0.05, as in iteration 2) needs fewer GFLOPs per
  query for `rp_sp` than for `rp_base`.
- **G5 (exploratory, no prediction).** Market-trained models evaluated directly on CONFIRM without retraining:
  does the ranking of baseline, multi-resolution and `sp_mixed` survive the domain shift?
- No prediction for full-cost mAP; reported as observed.

## Amendment A2 (2026-12-01, before any ablation result): factorising sp_mixed's lead over multi-resolution

**Observation that motivated it (exploratory, existing checkpoints; `runs3/decomp_test_existing.json`,
`iter3_decomp.py`).** Against equal-time multi-resolution augmentation, `sp_mixed` leads by a similar amount in
symmetric retrieval (both sides cheap: +0.96 at 192x96, +0.90 at 128x64), asymmetric retrieval (+1.09, +1.06) and
full-to-full (+1.26), and both have the same compatibility gap at 128x64 (sym − asym: −2.31 vs −2.16). So the lead
is better representations at every budget, not better compatibility. Against the plain baseline the gain is
compatibility (baseline 128x64: 53.05 symmetric, 60.13 asymmetric).

**Confounds in that comparison.** Multi-resolution augmentation draws full resolution in 1 step of 5 and never
trains with merging; `sp_mixed` makes a full pass every step and a cheap pass from a resolution/merging mixture,
on the same images, with alignment.

**New control `bm236` (3 seeds, Market-1501, 236 epochs, `--train-budget-mixed`):** one pass per step whose budget
follows `sp_mixed`'s distribution exactly (full with p = 1/2, else resolution or merging with p = 1/2 each), on
independent steps (unpaired), no alignment. Telescoping factorisation of `sp_mixed − mres236`:
1. budget distribution = `bm236 − mres236`;
2. pairing (same image at full and cheap budget in one step, both supervised) = `i3_nosd − bm236`;
3. alignment = `sp_mixed − i3_nosd`.
Each term gets its hierarchical-bootstrap interval, at full, 192x96, 128x64 and merging, symmetric and asymmetric.

**Predictions.** Q1: `bm236 > mres236` under merging (it trains merging) and at full (more full-resolution steps).
Q2 (two-sided, no direction predicted): pairing term at 128x64 asymmetric. Q3: as in P1, alignment term > 0 at
128x64. Training GPU-hours of `bm236` are measured; ToMe merging changes step time, so the equal-time property is
checked, not assumed.

## Amendment A3 (2026-12-01, before the user has the data): MSMT17 as the real-world confirmation

The user is requesting MSMT17 under its release agreement (academic use only, no redistribution, no images in
publications; results may be reported). When the data arrives: `make_msmt17_market.py` (asserts the standard
protocol: 32,621 training images of 1,041 identities, 11,659 queries, 82,161 gallery images); `iter2_embed.py`
needs a streaming mode first (its in-RAM image cache would need about 18 GB for the MSMT17 test set).

**Runs (fixed now; 3 seeds each; recipes exactly as on Market-1501 and RandPerson; no test evaluation during
training; the test split evaluated once per configuration):** `ms_base` (120 epochs), `ms_mres236` (236 epochs,
equal-time multi-resolution), `ms_sp` (`sp_mixed`, 120 epochs). Estimated 1.0-1.2 GPU-h per run (about 2.5x
Market-1501). No hyperparameter is tuned on MSMT17.

**Hypotheses** (same definitions and statistics as G1-G4 in amendment A1, on the MSMT17 test split):
- **M-G1** `ms_sp` beats `ms_mres236` at 128x64 and under merging.
- **M-G2** `ms_sp`'s full-minus-128x64 gap exceeds its Market-1501 gap (2.45 mAP).
- **M-G3** AP-loss concentration (worst 10 % share at 128x64) is higher for `ms_sp` than `ms_base`.
- **M-G4** CALM top-1-consistency calibration (delta 0.05) needs fewer GFLOPs for `ms_sp` than for `ms_base`;
  calibration/evaluation split by query identity (`iter3_calib.py` and the iteration-2 adaptive procedure).
- **Exploratory:** Market-1501-trained models evaluated on MSMT17 without retraining; ablation results from
  Section 2 are not rerun on MSMT17 unless a later dated amendment says so.

## Amendment A4 (2026-12-05, before i3_alignonly_s2 and i3_nosg_s2 have finished): alignment-only cheap branch

**What motivated it (development evidence, Market-1501 test, provisional).** With 2 seeds, removing the identity
losses from the cheap pass (`i3_alignonly`, `--sd-cheap-sup 0`) gave 84.83 mAP at full cost versus 83.95 for
`sp_mixed` (3 seeds), with no loss at 128x64 (81.57 vs 81.50) or under merging r=11 (82.71 vs 82.37). Removing the
alignment loss cost 1.6 at 128x64; removing stop-gradient cost 1.2-1.7 at every budget. Gradient logs (all runs,
every 50 steps): the cosine between full-pass and cheap-pass identity gradients is positive throughout (+0.24 to
+0.89; P4 as worded is not supported: no fall, no conflict), but the cheap-pass gradient norm is 1.2-2.1x the
full-pass norm from the first epochs on. Interpretation (correlational only): the labelled cheap pass supplies most
of every identity update and steers the shared weights partly away from the full objective without conflicting with
it. MutualNet (Yang et al., ECCV 2020) already trains sub-configurations by distillation only, with labels only for
the full configuration; `sp_align` is that design applied to `sp_mixed`'s resolution/merging budgets with a cosine
embedding alignment. It is not claimed as a new mechanism.

**Decision rule on Market-1501 (development), fixed now.** After `i3_alignonly_s2` finishes, compare
`i3_alignonly_s{0,1,2}` (B) with `sp_mixed_s{0,1,2}` (A, `runs2/iter1_test/`) using `iter3_stats.py`
(hierarchical bootstrap, 10,000 replicates, asymmetric mAP). Adopt `sp_align` as the iteration-3 method candidate
only if BOTH hold:
1. full cost (256x128): the 95 % interval of B - A lies entirely above 0;
2. 128x64 and merging r=11: the lower bound of B - A is above -0.5 mAP (non-inferiority margin 0.5 mAP, the
   smallest difference resolvable on Market-1501 with 3 seeds).
If either fails, `sp_align` is not adopted; the ablation is reported as a mechanism result only, and no
confirmation runs are made for it.

**Confirmation runs if adopted (3 seeds each, recipe identical to `rp_sp` / `ms_sp` except `--sd-cheap-sup 0`;
120 epochs; trained on TRAIN only; evaluated once):** `rp_align` on RandPerson (CONFIRM), and `ms_align` added to
amendment A3 on MSMT17 (test split). Training GPU-hours are measured and reported.

**Hypotheses (judged on RandPerson CONFIRM and, when available, MSMT17 test; hierarchical bootstrap):**
- **A4-H1.** `align` > `sp` at full cost (interval excludes 0).
- **A4-H2.** `align` is non-inferior to `sp` at 128x64 and under merging r=11 (lower bound > -0.5 mAP).
- **A4-H3.** `align` is non-inferior to the single-pass baseline at full cost (lower bound > -0.5 mAP), i.e. the
  full-budget deficit is removed.
- **A4-H4.** `align` > equal-time multi-resolution (`mres236`) at 128x64 and under merging (as G1 for `sp`).
- Exploratory: AP-loss concentration and CALM calibration cost for `align`, reported next to G3/G4 without a
  prediction.
A hypothesis supported on RandPerson but not on MSMT17 is reported as not confirmed on real data.

## Amendment A5 (2026-12-05, before any rp_align run exists): exploratory deviation from A4, approved by the user

**Outcome of A4's gate.** With 3 seeds (`runs3/stats_alignonly_vs_sp.md`), alignonly - sp_mixed was +0.80
[+0.39, +1.19] at full cost (criterion 1 met), +0.23 [-0.27, +0.71] under merging r=11 (met), but -0.03
[-0.52, +0.44] at 128x64: the lower bound missed the -0.5 non-inferiority margin by 0.02 mAP. Under A4, `sp_align`
was therefore not adopted and no confirmation runs were to be made.

**Deviation.** The user explicitly approved running `rp_align` on RandPerson anyway (2026-12-05). This is a
deviation from A4's decision rule and is labelled as such wherever its results appear.
- Runs: `rp_align_s{0,1,2}`, recipe identical to `rp_sp` except `--sd-cheap-sup 0` (120 epochs, TRAIN only, no test
  evaluation during training); DEV and CONFIRM embedded once; calconf embedded for the exploratory calibration.
- Analysis: A4-H1..H4 are evaluated on CONFIRM exactly as written in A4 (same statistics, margins and comparison
  groups), but every result is reported as **exploratory**, not confirmatory: the gate that should have licensed a
  confirmation was not passed. A supported hypothesis here is evidence for a future pre-registered test, not a
  confirmed claim.
- Not covered: MSMT17. `ms_align` is not added to amendment A3 by this deviation.
