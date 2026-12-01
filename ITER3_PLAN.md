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
