# Iteration 2: supervisor brief

**What CALM can and cannot do for budget-compatible ViT re-ID.** Prepared 2026-12-01.
Full report: [REPORT_ITERATION2.md](REPORT_ITERATION2.md). Hypotheses written before any result:
[ITER2_CALM_STUDY.md](ITER2_CALM_STUDY.md). Iteration 1: [SUPERVISOR_BRIEF.md](SUPERVISOR_BRIEF.md).

## In three sentences

We tested whether the ideas of Confident Adaptive Language Modeling (CALM) improve our cheap-query method
`sp_mixed`: spend more compute only on the queries that need it, and certify the result without labels.
Per-query adaptive compute does **not** beat fixed budgets on Market-1501, because no label-free signal finds the
hard queries well enough. But CALM's calibration does work, and it is cheap only after our compatibility training.
`sp_mixed` itself now beats the two baselines iteration 1 lacked, at exactly equal training time.

## 1. Question and starting point

Iteration 1 trained one ViT-S so that a cheap query (smaller image or merged tokens) can be matched against a
gallery indexed once at full cost. CALM ([Schuster et al., NeurIPS 2022](https://arxiv.org/abs/2207.07061)) exits
a language model early, per token, once a confidence passes a threshold. That threshold is calibrated on unlabeled
data, so the output stays consistent with the full model with a stated probability. Could the same be done per
query in retrieval?

## 2. What changed in the protocol (iteration 1's main flaw)

- **Validation split.** 601 training identities for fitting, 150 held out for validation (630 queries, 1,730
  gallery images). Every design choice was made on validation.
- **Test used once.** Final configurations were retrained on all 751 identities with 3 seeds, and each was
  evaluated on test once. Two choices also had their test criterion written down before the test run.
- **Missing baselines added:** single-pass multi-resolution augmentation (at equal training time) and a smaller
  ViT-Tiny with its own gallery.
- **Cost accounting:** training GPU-hours, analytic GFLOPs, and measured single-query latency (GPU and CPU).
- **Size:** 24 new training runs, 8.06 training GPU-hours (evaluation not included).

## 3. Hypotheses and verdicts

| # | Hypothesis (pre-registered unless marked) | Verdict | Key number |
| --- | --- | --- | --- |
| H1 | There is headroom for per-query compute | **Supported, if loss is measured as AP** | Oracle: +1.05 mAP at +10 % compute (test). CALM's top-1 criterion is the wrong target |
| H2 | Depth exits with reuse beat fixed budgets | **Refuted** | At 0.75 GFLOPs: exit after block 3 gives 50.4 test mAP, a 128x64 query 81.5 |
| H3 | Retrieval confidence predicts consistency | **Partly** | Predicts top-1 agreement well; predicts AP loss poorly (AUROC 0.64, break-even 0.84) |
| H4 | CALM calibration gives valid, useful guarantees | **Valid; useful only after compatibility training** | 5 % guarantee: 0.80 GFLOPs for `sp_mixed`, 2.99 for the baseline |
| H5 | A margin certificate (`margin > 2 · drift`) holds and certifies queries | **Valid but vacuous** | 0 violations, 0 % certified |
| H6 | CALM-style exit training keeps full accuracy | **Refuted** | −1.2 mAP at full depth (validation) |
| H7 | Exits in `sp_mixed` cut single-image GPU latency (**post hoc**) | **Partly** | 15 % faster for −1.09 mAP, but exits cost 0.8 mAP at full depth and up to 2.0 at low resolution |

## 4. Benchmark comparison on test (our own runs only)

mAP (%), mean ± std over 3 seeds, cheap query against the full-cost gallery, Market-1501 test split.

| Method | Train GPU-h | Full, 2.93 G | 192x96, 1.62 G | Merge r=11, 1.41 G | 160x80, 1.12 G | 128x64, 0.72 G |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline, 216 epochs (iteration 1) | 0.36-0.40 | **85.11 ± 0.15** | 82.06 ± 0.18 | 78.97 ± 0.10 | 75.72 ± 0.51 | 57.45 ± 2.34 |
| Multi-resolution augmentation, 236 epochs (new) | 0.39-0.40 | 82.69 ± 0.22 | 82.51 ± 0.21 | 79.00 ± 0.32 | 81.85 ± 0.13 | 80.44 ± 0.09 |
| **`sp_mixed`** (iteration 1) | 0.35-0.44 | 83.95 ± 0.15 | **83.60 ± 0.14** | **82.37 ± 0.27** | **83.01 ± 0.15** | **81.50 ± 0.22** |
| `sp_mixed` − multi-resolution | | +1.26 | +1.09 | +3.38 | +1.16 | +1.05 |

- All five `sp_mixed` advantages are **clear**: at least 3.4 under both noise conventions (also +1.24 at 224x112).
- The 40 extra epochs over the earlier 196-epoch baseline closed only 0.2-0.4 of the gap, so the advantage of
  two-pass compatibility training is not a training-time artefact.
- **Small model.** A full ViT-Tiny with its own gallery (0.78 GFLOPs per query) reaches 80.26 ± 0.25, against
  81.50 for `sp_mixed`'s 128x64 query (0.72 GFLOPs): +1.24, clear. ViT-Tiny's gallery is about 4x cheaper to index.
- **Unchanged from iteration 1:** `sp_mixed` is still not clearly better than the frozen-gallery student (not retested).

Sources: `runs2/summary_test_final3.md`, `runs2/compare_test_mres236_vs_sp_mixed.md`.

## 5. Three findings worth discussing

**(a) Why per-query compute fails here.** It needs three things at once:
- a cheap pass that ruins only a few queries;
- escalation that reuses the cheap computation;
- a label-free signal that spots the ruined queries.

Compatibility training gives the first: 61 % of the AP loss falls in the worst 10 % of queries, against 30-32 %
for the baselines. Depth would give the second but is a weak knob. The third fails:
- the best signal reaches AUROC 0.64, below the 0.84 needed;
- seven signals were tried, including CALM's three measure types;
- a 3.8x larger training set did not improve the learned predictors.

**(b) Calibration is where CALM helps.** At δ = 0.05 the guarantee is: at most 5 % of queries change their top-1
match relative to the full model. It is calibrated on unlabeled queries with Learn-then-Test
([Angelopoulos et al., 2021](https://arxiv.org/abs/2110.01052)).

| Test, 3 seeds | GFLOPs per query | mAP | Trials violating δ (allowed 5 %) |
| --- | --- | --- | --- |
| Baseline, 120 epochs | 2.99 (more than full cost) | 82.77 | 1.7 % |
| `sp_mixed` | **0.80** | 81.70 | 2.0 % |

**(c) The cost measure decides the ranking.** In GFLOPs and CPU time, depth exits lose badly to lower
resolution. For one image on a GPU, a smaller input saves nothing (about 6.1 ms at every resolution, launch
overhead), while each skipped block saves about 0.47 ms. So depth exits are the only knob that cuts that latency.

| GPU batch 1 | 4.70 ms (exit 9) | 5.16 ms (exit 10) | 5.64 ms (exit 11) | 6.09 ms (full) |
| --- | --- | --- | --- | --- |
| `sp_mixed` + exits (test mAP) | 81.74 | 82.86 | 83.38 | 83.17 |
| `sp_mixed` without exits | — | — | — | 83.95 |

## 6. Rejected improvements (all reported)

| Tried | Validation | Test | Why rejected |
| --- | --- | --- | --- |
| Relational (pairwise) alignment | Worse at every budget | Not run | Validation |
| Escalating the 10 % least confident 128x64 queries to 192x96 | +0.14 | −0.13 ± 0.03 (pre-specified) | Selection effect |
| Margin-preservation loss (ranking-aware drift penalty) | +0.33 at 128x64 | +0.15, a tie (criterion fixed in advance) | Mechanism not confirmed; doubles calibration cost |
| Adaptive exit policies | 0.7-8.5 below fixed exits | Not run | Validation |

## 7. Contribution, honestly sized

Prior work already covers:
- early exits for re-ID ([DaRe](https://arxiv.org/abs/1805.08805), CVPR 2018; HashReID, 2023);
- exits compatible with the full model (ICAR, 2025, image-text);
- risk-controlled early exiting in vision (Fast yet Safe, NeurIPS 2024);
- conformal guarantees in retrieval (ConANN, RCIR).

**Not found in what was read:** a CALM-style analysis of cheap queries against a fixed full-cost gallery,
covering oracle headroom, loss concentration, the predictor quality needed to break even, and the finding that
compatibility training is what makes a label-free guarantee cheap. This is an empirical and analytical
contribution, **not a new method**.

## 8. Limitations

- One dataset, with natively 128x64 crops; resolution conclusions may not transfer to high-resolution data.
- Validation is near its ceiling (about 93 mAP, 150 identities). It mis-ranked three choices whose test effects
  were under 1 mAP (escalation, exits, margin term). The pre-specified tests caught each one.
- Development models have one seed; development training times were measured with a shared GPU (rough).
- The guarantees cover top-1 agreement, not mAP; mAP-level risk control would need labels.
- Latency is from one machine (RTX 5080, Ryzen 7 7800X3D); GFLOPs are analytic.

## 9. What I need to disclose

1. **`sp_mixed` was configured in iteration 1, partly on test results.** The new baselines were configured on
   validation. This asymmetry favours `sp_mixed` in Section 4.
2. **H7 is post hoc.** It was formulated after the latency measurement.
3. **The test set was used once per final model, but for eight model groups.** Multiple comparisons on one test
   split; no correction applied.
4. **The noise rule** (clear = at least 2 under both the combined and the seed-paired std) is a heuristic fixed in
   iteration 1, not a significance test.
5. **Calibration uses unlabeled test queries**, split 50/50 into calibration and evaluation, as CALM does.
6. **AI assistance.** An AI assistant (Claude Code) wrote the code, ran the experiments, read CALM in full and
   the related work partly through summaries, and drafted these documents. I still need to read CALM and the
   closest papers myself.

## 10. Proposed iteration 3

1. **Second dataset first** (CUHK03-NP or MSMT17; needs my sign-up). Every resolution conclusion depends on it.
2. **Stronger validation:** more held-out identities or several development seeds before any sub-1-mAP design work.
3. **Deployment tool, not a new mechanism:** CALM calibration to pick the cheapest budget with a label-free
   guarantee.
4. **If training-side work continues:** target rank-relevant drift with negatives from a memory bank of
   gallery-like images. The two in-batch attempts failed.

**Decisions requested:** Is "an empirical account of when confident adaptive compute pays off" an acceptable
contribution, or is a new mechanism required? Which second dataset? Should per-query adaptivity be dropped?
