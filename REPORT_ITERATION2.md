# Iteration 2: what Confident Adaptive Language Modeling (CALM) can and cannot do for budget-compatible re-ID

**Report of 2026-11-29, completed 2026-11-30.** Market-1501, ViT-S/16. Study note and pre-registered hypotheses, written before any
result: `ITER2_CALM_STUDY.md`. All numbers are our own runs unless marked as published.

## Summary

**Question.** Can CALM's ideas improve our cheap-query method (`sp_mixed`) or motivate an alternative?
CALM (Schuster et al., NeurIPS 2022) exits early per token when a confidence passes a threshold, and
calibrates that threshold on unlabeled data so the output stays consistent with the full model.

**What we did.**
- Fixed the development protocol: every design decision was made on 150 held-out training identities.
- Mapped CALM's components onto retrieval: oracle, early exit with reuse, confidence measures, weighted
  exit training, calibration. Derived a retrieval-specific consistency bound.
- Tested each component, plus two baselines the iteration-1 audit said were missing.
- Used the test split once, at the end.

**Answer, in short.**
1. **Per-query adaptive computation does not help on this dataset** (CALM's core). There is real headroom: for
   `sp_mixed`, an oracle that knows which queries lose accuracy would gain +1.05 mAP at +10 % compute (3 seeds,
   test). But no label-free signal finds those queries well enough. Break-even needs an AUROC of about 0.84;
   the best signal has 0.64. Seven signals were tested, including CALM's three types of measure. A 3.8x
   larger leave-one-out training set did not improve the learned predictors: they are not short of data.
2. **CALM-style depth early exiting is dominated by lower input resolution in GFLOPs and CPU time.** At about
   0.75 GFLOPs an exit after block 3 gives 50.4 test mAP, against 81.5 for `sp_mixed`'s 128x64 query. But for
   one image on the GPU, depth is the only knob that reduces latency (Section 7.1), which prompted H7.
   On test (3 seeds) H7 holds only in part. `sp_mixed` trained with exits is 15 % faster at exit 10 for
   −1.09 mAP. But the exits cost 0.78 mAP at full depth and 0.9-2.0 mAP at lower resolutions, which VAL had
   not shown. So it is a separate model for latency-bound GPU serving, not a free upgrade (Section 7.2).
3. **CALM's calibration works, and it is cheap only after compatibility training.** A guarantee of at most 5 %
   top-1 disagreement with the full-cost system, calibrated on unlabeled queries, held in practice. It costs
   2.99 GFLOPs per query for the ordinary model (more than full cost) but **0.80 GFLOPs for `sp_mixed`**.
4. **A retrieval consistency certificate** (`margin > 2 · drift` implies an unchanged top-1) is exact but
   certifies almost nothing. The rank-relevant part of drift is only 6-11 % of its norm. `sp_mixed` cuts drift
   2.3x but the *rank-relevant* loss of true matches about 9x.
5. **Baselines the iteration-1 audit asked for (3 seeds, test).** Single-pass multi-resolution augmentation
   gets most of the way, but at exactly equal training time `sp_mixed` beats it by **+1.05 to +1.26 mAP at every
   resolution and +3.38 under merging** (all clear; +1.35 to +1.48 against the shorter 196-epoch run). It also beats a full ViT-Tiny with its own gallery by +1.24
   at equal query cost. Two-pass compatibility training is therefore justified against these baselines, while
   still tying the frozen-gallery student (iteration 1).
6. **Rejected improvements:** relational (pairwise) alignment; intermediate-budget escalation (pre-specified
   on validation; −0.13 ± 0.03 on test); a margin-preservation term (+0.33 on validation, +0.15 on test at
   128x64, a tie; Section 7.3). Depth exits are not an improvement of `sp_mixed` but a latency
   trade-off (point 2).

**Contribution.** An empirical, mechanistic account of *when* confident adaptive computation can pay off for
cheap-query retrieval, and of what compatibility training changes. It is not a new method. The useful
deployment idea is CALM's calibration applied to choosing a budget with a label-free guarantee.

---

## 1. Development protocol (fixes iteration 1's main flaw)

- `make_split.py`: the 751 training identities are split, as in iteration 1's map baseline, into 601 FIT and
  150 VAL identities. VAL forms its own retrieval task: one query per (identity, camera), 630 queries, 1,730
  gallery images, Market-1501 rules.
- Development models are trained on FIT only, with test evaluation disabled during training (`--no-test-eval`).
- Every choice in this report was made on VAL: which knob, signal, training variant and cascade.
- Final configurations were retrained on all 751 identities with 3 seeds and evaluated once on test.
- CALM-style calibration uses **unlabeled** test queries in random 50/50 calibration and evaluation splits, as
  CALM does. Label-free consistency needs no identity label.
- Caveat: VAL's gallery is about 9x smaller than test's, so VAL mAP is higher and some VAL quantities shift on
  test (e.g. the break-even AUROC: 0.70 on VAL, 0.84 on test).

Code added (no existing result changed; old checkpoints give bit-identical embeddings with the new code):

| File | Purpose |
| --- | --- |
| `make_split.py` | FIT / VAL split |
| `train.py` flags | `--id-subset`, `--no-test-eval`, `--exits` (CALM-weighted exit heads), `--train-res-random` (multi-resolution baseline), `--sd-rel` (relational alignment) |
| `common.py` | Optional exit heads (own LayerNorm and BNNeck per exit, shared classifier) |
| `iter2_embed.py` | Per-query statistics for every budget (resolution x exit, merging) |
| `iter2_analyze.py` | Fixed budgets, loss concentration, oracles, confidence AUROC, exit policies, certificate, LTT calibration |
| `iter2_signals.py` | Further label-free signals (norms, flip agreement, embedding probe) |
| `iter2_breakeven.py` | Predictor quality needed for a cascade to pay off |
| `iter2_drift_proj.py` | Projected (rank-relevant) drift |
| `iter2_summary.py` | Seed-aggregated test summary, including CALM calibration |
| `iter2_latency.py` | Measured exit latency |
| `run_iter5_*.sh` | Queues (no git operations) |

## 2. CALM, and how it maps onto this problem

Full study: `ITER2_CALM_STUDY.md`.

| CALM component | Our counterpart | Tested in |
| --- | --- | --- |
| Local oracle (first layer agreeing with the final one) | Cheapest budget whose result agrees with the full-cost query | 3.1 |
| Early exit with state reuse | Exit after ViT block l; escalation continues the same pass | 3.2 |
| Softmax response, saturation, learned exit classifier | Gallery margin, top-1 similarity, cos between exits, classifier softmax margin, learned models | 3.3 |
| Weighted per-layer loss `ω_i = i / Σ j` | `--exits` training | 3.2 |
| LTT calibration for textual consistency | Label-free top-1 consistency with the full query | 3.5 |

Two parts of CALM have no counterpart, because a query is one decision, not a sequence: state propagation for
skipped tokens, and the decaying threshold.

## 3. Results on the validation split (development models, one seed)

### 3.1 Is there headroom for per-query compute? (H1)

| VAL, cheap 128x64 query | Dev baseline | Dev `sp_mixed` |
| --- | --- | --- |
| mAP full / 128x64 | 93.80 / 79.57 | 93.26 / 91.92 |
| Same top-1 identity as the full query | 93.7 % | 99.8 % |
| Queries losing more than 1 AP point | 51 % | 19 % |
| Share of total loss in the worst 10 % of queries | 50 % | **85 %** |
| mAP if the worst 10 % were escalated to full (oracle) | 86.94 | **93.61** |

**CALM's own consistency criterion is the wrong target here.** A query can keep its top-1 identity while true
matches lower in the ranking slip. The top-1 oracle therefore scores *below* fixed budgets at equal cost
(baseline: 85.65 vs 88.15).

Measured by AP loss, though, there is headroom, and compatibility training **concentrates** the loss in few
queries. H1 is supported in this form.

### 3.2 Depth early exits with reuse (H2, H6)

`dex`: the baseline with exit heads after blocks 3-11, trained in one pass with CALM's weights.

| VAL mAP | ~0.75 G | ~1.0 G | ~1.25 G | ~1.5 G | full |
| --- | --- | --- | --- | --- | --- |
| `dex` exits (blocks 3 / 4 / 5 / 6) | 77.31 | 83.20 | 87.40 | 89.73 | 92.59 |
| Dev `sp_mixed`, resolution (128x64 / 160x80 at 1.12 G) | 91.92 | 92.56 | — | — | 93.26 |
| Dev baseline | — | — | — | — | 93.80 |

- H2 is refuted. At equal cost, depth exits are 14 mAP behind resolution-trained queries.
- Every exit policy falls 0.7-8.5 mAP below `dex`'s own fixed frontier.
- Exit training also costs 1.2 mAP at full depth (H6 refuted).
- On test (one seed, descriptive): block 3 gives 50.41, full 81.05, against 81.50 for `sp_mixed` at 128x64.
- **Why:** a ViT's early blocks hold little identity information, while on Market-1501 (native 128x64 crops) a
  4x smaller input loses almost none. Reuse cannot compensate for a much worse knob.
- `dspex` (`sp_mixed` with exits) was stopped after 16 epochs because this result made it uninformative. Its
  checkpoint is kept.

### 3.3 Confidence measures (H3)

AUROC for "same top-1 identity as the full query" at `dex`'s exits:

| Exit | Margin s1−s2 | Top-1 similarity | Saturation `cos(e_l, e_{l−1})` | Classifier softmax margin |
| --- | --- | --- | --- | --- |
| block 3 | 0.615 | 0.852 | 0.500 | 0.644 |
| block 6 | 0.645 | 0.863 | 0.589 | 0.629 |
| block 9 | 0.794 | 0.981 | 0.466 | 0.601 |
| block 11 | 0.884 | 0.939 | 0.895 | 0.916 |

These rank like CALM's measures. The top-1 similarity (our analogue of softmax response) is the strongest, and
saturation is close to chance, as CALM reports it to be its weakest measure.

**But predicting AP loss is harder.** For dev `sp_mixed` at 128x64, AUROC for "AP loss > 1 point":

| Signal (label-free) | AUROC |
| --- | --- |
| Top-1 similarity | 0.671 |
| Learned model on the similarity profile (CALM-style exit classifier) | ≈ top-1 similarity (cascade gain −0.02) |
| Learned linear probe on the cheap embedding (CALM's hidden-state classifier) | 0.658 |
| Horizontal-flip agreement (costs a second pass) | 0.626 |
| BNNeck norm | 0.532 |
| Feature norm | 0.406 |

### 3.4 How good would a predictor need to be?

Synthetic predictors of controlled quality (`iter2_breakeven.py`). Cheap 128x64 queries, the top 10 %
escalated to full cost:

| Model | Break-even AUROC (VAL) | Gain at AUROC 0.84 / 0.91 |
| --- | --- | --- |
| Dev `sp_mixed` | about 0.70 | +0.29 / +0.49 |
| Dev baseline | about 0.98 | negative |

Compatibility training makes adaptivity *possible in principle* by concentrating the loss. The signals we have
sit just below what it needs.

**Is the learned predictor only short of data? No** (`iter2_loo_probe.py`, added 2026-11-30, evaluation only).
- Setup: every one of the 2,360 VAL images is a query once, against all other VAL images (leave-one-out).
  That is 3.8x the 621 standard VAL queries. The 5 folds are grouped by identity, and the regularisation was
  fixed in advance. The target is "loses more than 1 AP point at 128x64".
- Sources: `runs2/dsp_s0/val_loo_probe_128x64.md`, `runs2/dmres196_s0/val_loo_probe_128x64.md`.

| AUROC, leave-one-out VAL (dev `sp_mixed` / dev multi-res) | 25 % of training folds | 50 % | 100 % |
| --- | --- | --- | --- |
| top-1 similarity alone (no training) | 0.710 / 0.684 | | |
| learned, similarity profile | 0.711 / 0.678 | 0.709 / 0.682 | 0.714 / 0.688 |
| learned, embedding + profile | 0.596 / 0.636 | 0.631 / 0.663 | 0.641 / 0.666 |

- The profile model is flat in training-set size and no better than the raw top-1 similarity. More data does
  not help it.
- The embedding probe improves with data (about +0.02 AUROC per doubling) but stays below the raw signal.
  Reaching break-even at that rate would need orders of magnitude more labelled queries (a rough
  extrapolation, not a measurement).
- Every cascade is below the fixed-budget frontier (−0.03 to −0.36 mAP), while the oracle gives +0.83.
- So the missing information is not in these label-free features, rather than hidden by a small training set.
  This answers Limitation 2's open question for these feature sets.

### 3.5 The margin certificate and CALM calibration (H4, H5)

**Certificate.** If unit-length cheap and full embeddings differ by `d`, each gallery similarity moves by at
most `d`, so a cheap margin `s1 − s2 > 2d` guarantees the same top-1.
- It held for every query and exit: 0 violations.
- But it certified **0 %** of (query, exit) pairs, even with the true drift. H5: valid but vacuous.

| VAL, 128x64 query | Drift d | Largest similarity change / d | Rank-relevant change / d | Mean rank-relevant change |
| --- | --- | --- | --- | --- |
| Dev baseline | 0.872 | 0.34 | 0.11 | −0.086 |
| Dev `sp_mixed` | 0.376 | 0.26 | 0.06 | −0.010 |
| Dev `sp_mixed` + relational term | 0.364 | 0.26 | 0.06 | −0.006 |

The bound is about 10x too pessimistic, because most drift does not move similarities to the gallery.
`sp_mixed`'s gain lies more in making drift **rank-neutral** (9x less systematic loss of true matches against
the hardest impostors) than in making it small (2.3x).

**CALM calibration (LTT with fixed-sequence testing and Hoeffding-Bentkus p-values, ε = 0.05).** On `dex`, 100
random splits of the VAL queries:
- the guarantee held in practice: at most 3 % of trials violated δ;
- but it bought little: at δ = 0.05 the calibrated exit policy used 2.39-2.65 GFLOPs.

H4: valid, not useful for depth exits.

### 3.6 Improvements tried on `sp_mixed` and baselines

| VAL mAP, one seed | Train GPU-h | Full | 192x96 | merge r=11 | 160x80 | 128x64 |
| --- | --- | --- | --- | --- | --- | --- |
| Dev baseline | 0.17 | **93.80** | 92.24 | 90.38 | 88.79 | 79.57 |
| Multi-resolution augmentation, 120 ep | 0.19 | 92.32 | 92.15 | 90.93 | 91.80 | 91.22 |
| Multi-resolution augmentation, 196 ep (equal time) | 0.28 | 92.82 | 92.48 | 91.15 | 92.05 | 91.18 |
| Dev `sp_mixed` | 0.31 | 93.26 | **92.89** | **92.81** | **92.56** | **91.92** |
| `sp_mixed` + relational alignment | 0.32 | 92.63 | 92.28 | 92.03 | 92.16 | 91.47 |
| `sp_mixed` + margin preservation (2026-11-30) | 0.33 | 93.36 | 93.07 | 92.68 | 92.73 | 92.25 |
| ViT-Tiny, own gallery (query GFLOPs 0.78 / 0.42 / 0.29 / 0.18) | 0.17 | 91.27 | 89.64 | — | 86.70 | 76.76 |

- **Relational alignment** moved the mechanism as intended (rank-relevant loss −0.010 → −0.006) but lowered
  mAP at every budget. Rejected.
- **Margin preservation** (`--sd-margin 1`, added 2026-11-30). For each training image, the cheap embedding's
  margin is mean cosine to its true matches minus cosine to the hardest impostor, both against the detached full
  embeddings of the batch. The term penalises only a margin below the full embedding's own margin,
  `relu(m(full) − m(cheap))`, so drift that does not hurt ranking is free (compare D3still's ranking term).
  - VAL: +0.33 at 128x64, +0.17/+0.18 at 160x80/192x96, −0.10 to −0.13 at 224x112 and under merging.
  - This meets the rule fixed before the result (at least +0.3 at 128x64 or merging, nothing below −0.2).
    Three-seed finals were therefore run.
  - The **mechanism was not confirmed** (`runs2/drift_proj_val_marg.md`, 128x64). Drift shrank 10 % (median
    0.376 → 0.340), but the rank-relevant loss did not: −0.0097 → −0.0106, and the rank-relevant share
    0.058 → 0.071. So any gain comes from smaller drift or is single-seed noise.
  - Test criterion, fixed before the test run: supported only if `final_spmarg` beats iteration 1's `sp_mixed`
    (same recipe without the term) at 128x64 by at least 2 under both noise conventions. Result: Section 7.3.
- **Multi-resolution augmentation** recovers most of the benefit; at equal time `sp_mixed` is 0.4-0.7 ahead at
  every resolution and 1.7 under merging. These GPU-hours were measured while other jobs shared the GPU, so they
  are rough (Section 8).
- **Intermediate escalation** (128x64 to 192x96 for the 10 % least confident) looked +0.14 on VAL. Pre-specified
  for test, it gave **−0.13 ± 0.03**: a selection effect, rejected.

### 3.7 Post-hoc hypothesis H7: depth exits for single-image GPU latency (validation, one seed)

H7 was formulated after the latency measurements (Section 7.1), so it is labelled post hoc. Hypothesis: a
compatibility-trained model with depth exits (`dspex`: `sp_mixed` plus exits after blocks 3-11) offers
single-image GPU latency below what any resolution can reach, at small accuracy cost.

| VAL mAP within a GPU batch-1 latency budget | ≤ 4.5 ms | ≤ 5.0 ms | ≤ 5.5 ms | ≤ 5.8 ms | about 6.1 ms (full) |
| --- | --- | --- | --- | --- | --- |
| Dev `sp_mixed` | — | — | — | — | 93.26 |
| `dex` (baseline + exits) | 91.55 | 91.71 | 92.43 | 92.60 | 92.59 |
| `dspex` | 91.53 | 92.09 | 92.48 | 93.23 (exit 11) | 93.08 |

| VAL mAP within a CPU batch-1 latency budget | ≤ 10 ms | ≤ 11 ms | ≤ 13 ms | ≤ 15 ms |
| --- | --- | --- | --- | --- |
| Dev `sp_mixed` | — | 91.92 | 92.56 | 92.89 |
| `dspex` | 91.31 (192x96, exit 8) | 91.54 | 92.31 | 92.78 |

- Exits cost `sp_mixed` little: full depth 93.08 vs 93.26, 192x96 92.73 vs 92.89. On the plain baseline the cost
  was 1.2 mAP.
- Training time rises about 40 % (0.44 vs 0.31 GPU-h).
- On the GPU, `dspex` reaches full accuracy 6 % faster (exit 11) and is 23 % faster at −1.2 mAP (exit 9).
- On the CPU it adds operating points below 10 ms and is about 0.2-0.4 below `sp_mixed` at equal latency.
- **Per-query adaptive exits are not expected to help here either.** On the GPU, an exit check costs 0.21 ms,
  about 45 % of a block, so the GFLOPs-based policies of Section 3.2 would be still worse in latency.
- Decision on VAL: H7 supported. Final configuration retrained with 3 seeds (Section 7.2).

## 4. Test results for iteration-1 models (3 seeds; no decision was based on these)

`iter2_summary.py` on `runs/{base,base_e216,sp_mixed}_s*`. The mAP values reproduce iteration 1 exactly, which
validates the new evaluation code on test. Source: `runs2/summary_test_iter1.md`.

| Test, cheap 128x64 | Baseline 120 ep | Baseline 216 ep | `sp_mixed` |
| --- | --- | --- | --- |
| mAP full / 128x64 | 84.45 / 60.13 | 85.11 / 57.45 | 83.95 / 81.50 |
| Queries losing > 1 AP point | 78.8 % | 80.6 % | 40.2 % |
| Share of total loss in the worst 10 % | 32 % | 30 % | 61 % |
| AUROC of top-1 similarity | 0.76 | 0.78 | 0.64 |
| Break-even AUROC | out of reach | out of reach | 0.84 ± 0.02 |
| Cascade gain at p = 0.1: oracle / top-1 similarity | −3.42 / −5.85 | −4.81 / −7.15 | **+1.05** / −0.50 |
| Pre-specified cascade 128x64 → 192x96 | −1.48 | −1.84 | −0.13 ± 0.03 |
| **CALM calibration, δ = 0.05**: GFLOPs / mAP | **2.99** / 82.77 | 3.02 / 83.40 | **0.80** / 81.70 |
| Trials violating δ (allowed 5 %) | 1.7 % | 3.7 % | 2.0 % |
| CALM calibration, δ = 0.10: GFLOPs / mAP | 2.35 / 79.39 | 2.44 / 80.07 | 0.72 / 81.51 |

**Reading.** For an ordinary model, a 5 % consistency guarantee is worthless: it needs more than full cost,
because the cheap pass is paid and then most queries are escalated. After compatibility training, the same
guarantee holds at 0.80 GFLOPs, a quarter of full cost. CALM's statistical machinery is sound for retrieval;
what makes it cheap is the training, not the adaptivity.

One caveat: a single cell, the 120-epoch baseline at δ = 0.10, violated in 5.67 ± 2.52 % of trials. That is
within the Monte Carlo error around ε = 5 %.

## 5. Why CALM's adaptive part fails here, and when it could work

Three conditions must all hold for confident per-query compute to beat fixed budgets:

| Condition | Here | Evidence |
| --- | --- | --- |
| (a) The cheap knob is not already near full accuracy for most queries | Holds only after compatibility training concentrates the loss | 3.1, 4 |
| (b) Escalation reuses the cheap computation, or the knob is very cheap | Depth reuses but is a weak knob; resolution is strong but cannot reuse | 3.2 |
| (c) A label-free signal predicts the loss well enough (AUROC above break-even) | Fails: 0.64 vs 0.84 on test | 3.3, 3.4, 4 |

CALM's tasks satisfy all three: early decoder layers predict most tokens, the softmax over the vocabulary is
informative, and the oracle uses 1.5 of 8 layers. In cheap-query retrieval the "prediction" is a full ranking,
and nothing in the cheap pass reveals which true matches will slip.

## 6. Contribution assessment against the literature

| Claim | Status |
| --- | --- |
| Early exits for re-ID | Prior work: DaRe (CVPR 2018), HashReID (2023) |
| Exit embeddings compatible with the full model | Prior work: ICAR (2025, image-text) |
| Risk-controlled early exiting in vision | Prior work: Fast yet Safe (NeurIPS 2024) |
| Conformal guarantees in retrieval | Prior work (recall or coverage): ConANN, RCIR |
| Margin certificate | Standard Lipschitz-margin reasoning; our use is an application |
| **Not found in what was read** | A CALM-style analysis of cheap queries against a **fixed full-cost gallery**: oracle headroom, loss concentration, break-even predictor quality, and the finding that compatibility training is what makes a label-free consistency guarantee cheap |

That is an empirical and analytical contribution, not a new method. All literature reading was done by the AI
assistant, partly through summarising tools.

## 7. Final comparison on test (3 seeds, 751 identities)

New runs: `runs2/final_{mres196,tiny}_s{0,1,2}` (configurations chosen on VAL, retrained on all identities,
`--no-test-eval`). Iteration-1 rows: `runs/{base,base_e216,sp_mixed}_s*`. Evaluation for all rows uses
`iter2_embed.py`, so iteration-1 numbers reproduce the iteration-1 report exactly. Source:
`runs2/summary_test_final.md`.

| Test mAP, 3 seeds | Train GPU-h | Full | 224x112 | 192x96 | merge r=11 | 160x80 | 128x64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline, 120 ep | 0.22 | 84.45 ± 0.49 | 83.67 ± 0.49 | 81.38 ± 0.35 | 77.42 ± 1.40 | 75.82 ± 0.43 | 60.13 ± 2.69 |
| Baseline, 216 ep | 0.36-0.40 | **85.11 ± 0.15** | **84.28 ± 0.12** | 82.06 ± 0.18 | 78.97 ± 0.10 | 75.72 ± 0.51 | 57.45 ± 2.34 |
| Multi-resolution augmentation, 196 ep (new) | 0.30-0.37 | 82.47 ± 0.17 | 82.43 ± 0.18 | 82.25 ± 0.17 | 78.71 ± 0.40 | 81.61 ± 0.20 | 80.02 ± 0.25 |
| **`sp_mixed`** | 0.35-0.44 | 83.95 ± 0.15 | 83.91 ± 0.16 | **83.60 ± 0.14** | **82.37 ± 0.27** | **83.01 ± 0.15** | **81.50 ± 0.22** |
| Multi-resolution augmentation, 236 ep (exact equal time, added 2026-11-30) | 0.39-0.40 | 82.69 ± 0.22 | 82.67 ± 0.21 | 82.51 ± 0.21 | 79.00 ± 0.32 | 81.85 ± 0.13 | 80.44 ± 0.09 |
| `sp_mixed` − multi-resolution 196 ep | | +1.48 | +1.47 | +1.35 | +3.66 | +1.41 | +1.47 |
| `sp_mixed` − multi-resolution 236 ep | | +1.26 | +1.24 | +1.09 | +3.38 | +1.16 | +1.05 |

All six differences against the 196-epoch run are **clear** under both noise definitions (combined std ratio
4.4-7.5, paired 3.8-14.9). That run had about 20 % less training time than `sp_mixed` (mean 0.33 vs 0.40 GPU-h).

**The exact equal-time baseline closes that gap** (`runs2/final_mres236_s{0,1,2}`, `run_iter5_mres236.sh`;
0.39-0.40 GPU-h, inside `sp_mixed`'s 0.35-0.44).
- The 40 extra epochs help the baseline by +0.22 to +0.42, a tie at every budget
  (`runs2/compare_test_mres236_vs_mres196.md`).
- `sp_mixed` still wins all six budgets clearly: +1.05 to +1.26 at every resolution and +3.38 under merging.
  The noise ratios are 4.3-8.1 combined and 3.3-25.9 paired (`runs2/compare_test_mres236_vs_sp_mixed.md`,
  `iter2_compare.py`).
- So the advantage of two-pass compatibility training over single-pass augmentation is not a training-time
  artefact. About 0.2-0.4 of the earlier gap was.
Plain multi-resolution augmentation also costs about 2 mAP at full resolution against the 120-epoch baseline.

**Small-model baseline (ViT-Tiny, its own gallery):**

| Query GFLOPs | 0.78 (256x128) | 0.59 (224x112) | 0.42 (192x96) | 0.29 (160x80) |
| --- | --- | --- | --- | --- |
| ViT-Tiny mAP | 80.26 ± 0.25 | 79.72 ± 0.24 | 77.61 ± 0.24 | 71.26 ± 1.10 |

At about equal query cost, `sp_mixed`'s 128x64 query (0.72 G) scores 81.50 ± 0.22, **+1.24 over a full-resolution
ViT-Tiny** (clear). ViT-Tiny also makes the gallery about 4x cheaper to index, which matters if the gallery is
re-embedded often.

Iteration 1's frozen-gallery student (`fg_mixed`, Suma-Tolias-style) remains `sp_mixed`'s closest competitor:
not clearly separated (iteration-1 report, Section 6.8).

**CALM findings on the new models.** The multi-resolution baseline behaves like `sp_mixed`: 59 % of its loss in
the worst 10 % of queries, oracle cascade +1.07, top-1-similarity cascade −0.61, break-even AUROC 0.84, top-1
AUROC 0.63. ViT-Tiny behaves like an ordinary model at low resolution (loss spread out, break-even out of reach).

## 7.1 Measured latency of exits and resolutions (`runs2/latency_exits.csv`; idle machine)

| Single query, ms | Exit after block 3 | 6 | 9 | 12 (full depth) | One exit check (head + search over 15,913) |
| --- | --- | --- | --- | --- | --- |
| GPU batch 1, 256x128 | 1.90 | 3.29 | 4.70 | 6.10 | 0.21 |
| GPU batch 1, 128x64 | 1.97 | 3.37 | 4.80 | 6.23 | 0.22 |
| CPU batch 1, 256x128 | 5.30 | 10.04 | 15.10 | 19.85 | 0.62 |
| CPU batch 1, 128x64 | 3.43 | 5.66 | 8.17 | 10.86 | 0.61 |

**This qualifies Section 3.2.**
- For one image on the GPU, a smaller input saves nothing (about 6.1-6.2 ms at every resolution: launch
  overhead). Every skipped block saves about 0.47 ms.
- So depth is the **only** knob that reduces single-image GPU latency. Depth exits are dominated only in
  GFLOPs and on the CPU.
- This motivated one post-hoc experiment, H7 (Section 3.7).

## 7.2 H7 on test: `sp_mixed` with depth exits (3 seeds, 751 identities)

Runs `runs2/final_spex_s{0,1,2}` (`--sd-mode mixed --exits 3,4,5,6,7,8,9,10,11`, configuration chosen on VAL),
test evaluated once (`runs2/final_test/final_spex_s*.npz`). Sources: `runs2/latency_frontier_test_cuda.md`,
`runs2/latency_frontier_test_cpu.md`, `runs2/summary_test_final2.md`. Latencies are the idle-machine measurements
of Section 7.1; `sp_mixed` = iteration 1's three seeds. Differences are paired by seed index; "comb." and
"paired" are |difference| divided by the combined std and by the std of the paired differences.

| Test mAP, GPU batch 1, 256x128 | latency | `final_spex` | vs `sp_mixed` full (83.95 ± 0.15, 6.09 ms) | comb. / paired |
| --- | --- | --- | --- | --- |
| exit after block 3 | 1.90 ms | 53.83 ± 1.45 | −30.12 | 20.7 / 19.8 |
| exit 6 | 3.29 ms | 76.35 ± 0.56 | −7.60 | 13.2 / 11.2 |
| exit 9 | 4.70 ms (−23 %) | 81.74 ± 0.26 | −2.21 | 7.4 / 6.2 |
| exit 10 | 5.16 ms (−15 %) | 82.86 ± 0.30 | −1.09 | 3.2 / 3.1 |
| exit 11 | 5.64 ms (−7 %) | 83.38 ± 0.26 | −0.57 (all 3 seeds lower) | 1.9 / 1.9 |
| full depth | 6.09 ms | 83.17 ± 0.35 | −0.78 | 2.1 / 2.1 |

| Test mAP at other budgets (full depth) | 224x112 | 192x96 | 160x80 | 128x64 | merge r = 11 |
| --- | --- | --- | --- | --- | --- |
| `sp_mixed` | 83.91 ± 0.16 | 83.60 ± 0.14 | 83.01 ± 0.15 | 81.50 ± 0.22 | 82.37 ± 0.27 |
| `final_spex` | 82.97 ± 0.30 | 82.48 ± 0.22 | 81.54 ± 0.27 | 79.49 ± 0.34 | 81.99 ± 0.42 |
| difference | −0.94 | −1.12 | −1.47 | −2.01 | −0.38 (tie) |

CPU batch 1 (best fixed budget within the latency target): `final_spex` is below `sp_mixed` at every target that
`sp_mixed` can reach (11 ms: 81.07 vs 81.50; 13 ms: 82.16 vs 83.01; 15 ms: 82.72 vs 83.60; 20 ms: 83.38 vs
83.95). Below 10.9 ms only `final_spex` has operating points (for example 79.86 at 9.65 ms, 192x96 exit 8).

**Verdict: H7 is only partly supported on test.**
- *Supported:* exits give single-image GPU latencies that no resolution or merging budget reaches. Exit 10 is
  15 % faster for −1.09 mAP; exit 9 is 23 % faster for −2.21. Both still beat the multi-resolution baseline's
  full model (82.47 at 6.09 ms) at exit 10.
- *Not supported:* "at small accuracy cost". Training exits into `sp_mixed` costs 0.78 mAP at full depth
  (borderline-clear, 2.1 under both conventions) and 0.9-2.0 mAP at reduced resolution (clear). The CALM
  calibration cost also rises (1.21 vs 0.80 GFLOPs at delta 0.05). Training time rises about 30 %
  (0.50-0.54 vs 0.35-0.44 GPU-h).
- *VAL did not predict this.* On VAL the full-depth cost was 0.18 and the 192x96 cost 0.16. Test costs are
  4-7x larger. VAL mAP is near its ceiling (about 93, 150 identities), which compresses differences below
  about 1 mAP. This is the second VAL-to-test reversal (after intermediate escalation, Section 3.6). A larger
  or harder validation set is needed to resolve sub-1-mAP design choices.
- *Deployment reading:* `final_spex` is a separate model for latency-bound single-image GPU serving, not a free
  upgrade. Where queries are batched, served on the CPU, or budgeted in GFLOPs, plain `sp_mixed` is better.

## 7.3 Margin preservation on test (3 seeds, 751 identities; criterion fixed before training)

Runs `runs2/final_spmarg_s{0,1,2}` (`--sd-mode mixed --sd-margin 1`, 0.40-0.41 GPU-h, the same as `sp_mixed`),
test evaluated once. Source: `runs2/compare_test_spmarg_vs_sp_mixed.md` (`iter2_compare.py`), and
`runs2/summary_test_final3.md` for the CALM rows.

| Test mAP, 3 seeds | Full | 224x112 | 192x96 | 160x80 | 128x64 | merge r=11 |
| --- | --- | --- | --- | --- | --- | --- |
| `sp_mixed` | 83.95 ± 0.15 | 83.91 ± 0.16 | 83.60 ± 0.14 | 83.01 ± 0.15 | 81.50 ± 0.22 | 82.37 ± 0.27 |
| `sp_mixed` + margin | 84.41 ± 0.23 | 84.28 ± 0.26 | 83.86 ± 0.21 | 83.28 ± 0.23 | 81.65 ± 0.13 | 82.50 ± 0.22 |
| difference (comb. / paired) | +0.46 (1.7 / 2.0) | +0.37 (1.2 / 1.6) | +0.26 (1.0 / 1.0) | +0.26 (1.0 / 1.1) | **+0.15 (0.6 / 0.6)** | +0.12 (0.3 / 0.8) |

**Verdict: not supported.**
- The pre-specified criterion (at least 2 under both conventions at 128x64) fails: +0.15 is a tie.
- The largest difference is at full resolution (+0.46, borderline), where the term should matter least. This
  inverts the VAL pattern (+0.33 at 128x64, +0.10 at full). It is a post-hoc observation, not a claim.
- The term makes CALM calibration twice as expensive: at delta = 0.05 it needs 1.61 GFLOPs per query against
  0.80. Top-1 agreement with the full model gets worse even where mAP does not.
- This agrees with the VAL mechanism check: the term reduced total drift, not rank-relevant drift.
- Lesson: a one-seed VAL gain of +0.33 is inside the noise of this protocol. The pre-specified test protected
  the report from a false positive here, as it did for intermediate escalation.

## 8. Limitations

1. One dataset with native 128x64 crops. Every conclusion about resolution may change on high-resolution data,
   where condition (a) of Section 5 may hold for more queries and depth or merging may fare better.
2. Development models have one seed; VAL is small (621 valid queries) and near its mAP ceiling (about 93),
   which hid sub-1-mAP costs that appeared on test (Sections 3.6, 7.2). A 3.8x larger leave-one-out set did
   not improve the learned predictors (Section 3.4), so their failure is not a data shortage.
3. Development training times were measured while other jobs shared the GPU, so they are rough.
4. The CALM consistency notions used are top-1 image and top-1 identity; mAP-level risk control needs labels.
5. Merging remains our ToMe-style variant (iteration-1 audit D1).

## 9. Recommendations for iteration 3

1. **Do not pursue per-query adaptive computation on Market-1501.** If revisited, the target is a predictor of
   *AP loss* above AUROC 0.84, possibly from intermediate tokens or a learned auxiliary head trained on a large
   held-out set.
2. **Test on high-resolution data first** (CUHK03-NP or MSMT17). Section 5's conditions are dataset-dependent.
3. **Use CALM's calibration as a deployment tool:** choose the cheapest budget that meets a label-free
   consistency guarantee. It is cheap only for compatibility-trained models.
4. **`sp_mixed` vs multi-resolution augmentation and ViT-Tiny is settled on Market-1501** (Section 7: clear wins
   at exactly equal training time). Whether the compatible-cheap-query setting is worth pursuing depends on a
   second dataset, and on whether `sp_mixed` can be separated from the frozen-gallery student.
5. **Training-side work** should target rank-relevant drift: the mechanism `sp_mixed` already exploits. Two
   attempts failed: relational alignment (worse on VAL) and in-batch margin preservation (test tie; it reduced
   total drift, not rank-relevant drift). A next design would take its negatives from a memory bank of
   gallery-like images rather than a 64-image batch.
6. **Strengthen the validation protocol before more sub-1-mAP design work.** VAL (150 identities, mAP about 93)
   mis-ranked three choices whose test effects were below 1 mAP (escalation, exits, margin term). Use more
   validation identities, several dev seeds, or a harder second dataset.
