# Iteration 2: what CALM offers this project (study note and pre-registered hypotheses)

Written 2026-11-29, **before** any iteration-2 result was seen. Paper: T. Schuster, A. Fisch, J. Gupta,
M. Dehghani, D. Bahri, V. Q. Tran, Y. Tay, D. Metzler, *Confident Adaptive Language Modeling*, NeurIPS 2022,
arXiv 2207.07061v2 (read in full from the PDF, including appendices A-E).

## 1. CALM in brief

| Component | What CALM does | Where in the paper |
| --- | --- | --- |
| Early exit | Token t is predicted from layer i < L if a confidence `c_t^i >= λ_t^i` (Eq. 4) | §3.2 |
| State propagation | An exited token's hidden state is copied to the skipped layers, so later tokens can attend to it | §3.2, §3.3.1 |
| Oracle | Exit at the first layer whose top prediction equals the final layer's: 1.53 of 8 decoder layers on CNN/DM with ROUGE-L 38.24 vs 38.32 | §3.3.1, §6 |
| Sensitivity analysis | Early perturbations hurt more, hence a threshold decaying over time (Eq. 5) | §3.3.2 |
| Training | Weighted sum of per-layer losses, `ω_i = i / Σ j` (Eq. 6), output head shared across layers | §3.4 |
| Confidence | Softmax response (top-1 minus top-2), hidden-state saturation `cos(d_t^i, d_t^{i-1})`, learned linear exit classifier trained on the consistency oracle | §3.5, App. D |
| Guarantee | Find threshold λ with `P(E[D(Y_early, Y_full)] <= δ) >= 1 - ε` (textual consistency, **label-free**) or the same for risk differences (needs references) | §1, §4, Defs. 1-2 |
| Calibration | Learn-then-Test: one null hypothesis per λ, Hoeffding(-Bentkus) p-values, fixed-sequence testing from the most conservative λ downwards; λ = 1 is always valid | §4.1-4.3, Prop. 1, Alg. 1 |
| Findings | Softmax response gives the largest layer savings; saturation is often below static baselines; the classifier is cheapest in FLOPs; up to about 3x speed-up | §6, Table 2 |

## 2. Mapping to cheap-query retrieval

| CALM | This project | Remark |
| --- | --- | --- |
| A generated token | A query image | One decision per query, no autoregression: CALM's state propagation and decaying threshold have no counterpart and are not used |
| Layer i of the decoder | Exit after ViT block l (depth) | Escalating continues the same forward pass: **no double payment**, unlike iteration 1's resolution cascade (E17) |
| Prediction = argmax over vocabulary | Prediction = top-1 gallery match | The "vocabulary" is the gallery, embedded once at full cost |
| Textual consistency `D(Y_early, Y_full)` | `1[top-1(cheap query) != top-1(full query)]` | Needs no labels, so calibration can use unlabeled deployment queries, as CALM does |
| Risk consistency | `max(0, AP_full - AP_cheap)` | Needs identity labels |
| Softmax response | Gallery margin `s1 - s2` (top-1 minus top-2 cosine); also the literal classifier softmax margin | The identity classifier covers training identities only; test identities are unseen |
| Saturation | `cos(e_l, e_{l-1})` between consecutive exit embeddings | Free at test time |
| Exit classifier | Logistic model on retrieval statistics, trained on the consistency oracle | Trained on validation queries, cross-fitted |

## 3. A retrieval-specific result: the margin certificate

Let `e_c` and `e_f` be the unit-length cheap and full-cost embeddings of a query, `d = ||e_c - e_f||`, and `g`
any unit-length gallery embedding. By Cauchy-Schwarz, `|e_c·g - e_f·g| <= d`. If the cheap query's best
gallery item beats every other by a margin `m = s1 - s2`, then under the full query the same item still beats
every other by at least `m - 2d`. Hence:

> **If `m > 2d`, the cheap query's top-1 equals the full query's top-1.**

At test time `d` is unknown, but a `(1 - α)` quantile `q` of `d`, estimated on calibration queries, gives a
rule "exit if `m > 2q`". This rule is wrong at most when `d > q`, so at most α of the time (marginally,
exchangeable queries). This links a *local* quantity (margin, drift) to a *global* constraint, as CALM links
local confidences to sequence-level consistency, but in closed form. It is a Lipschitz-margin argument, the
same as in certified robustness (e.g. Tsuzuku et al. 2018), and is not claimed as new mathematics. It is
conservative because it assumes the worst-case direction of drift. It predicts that training which lowers drift
*relative to the margin* raises the number of queries that can exit safely.

## 4. Related work found (iteration-2 search, 2026-11-29)

| Work | Closest overlap | Difference |
| --- | --- | --- |
| DaRe (Wang et al., CVPR 2018) | Re-ID exits; queries routed by nearest-gallery distance; shared computation | CNN; gallery embedded at the same stage; no guarantee |
| HashReID (Nikhal et al., arXiv 2308.11900) | Re-ID exits with a learned router | ResNet hash codes; per-stage evaluation; no cross-exit compatibility found; no guarantee |
| ICAR (Williams-Lekuona, Cosma, arXiv 2512.15372) | ViT exits whose embeddings are compatible with the full path (early + full contrastive loss) | Image-text retrieval; human complexity labels for routing; no oracle; no guarantee |
| Fast yet Safe (Jazbec et al., NeurIPS 2024) | CALM-style risk control for early-exit vision models | Classification, segmentation, generation; no retrieval |
| ConANN (VLDB 2025), RCIR (AAAI 2025) | Conformal guarantees in retrieval | Recall or coverage of the search, not compute adaptivity |
| LGViT (2023), ViT-FREE (2026) | Early-exit ViTs | Classification; face recognition with fixed exits |

Not found in what was read: depth exits of one ViT re-ID model matched against its own **fixed full-depth
gallery**, with a consistency oracle and calibrated top-1 consistency. That would be an adaptation of CALM,
not a new framework.

## 5. Pre-registered hypotheses and how each could fail

| # | Hypothesis | Evidence that would refute it |
| --- | --- | --- |
| H1 | There is real headroom for per-query compute: a consistency oracle is much cheaper than the fixed budget of equal mAP | Oracle cost close to the fixed frontier, as E17's flat curve hints for resolution |
| H2 | Depth exits with reuse avoid E17's double payment and can beat fixed budgets at equal cost | Early exits so weak that the policies stay below the resolution frontier |
| H3 | Retrieval margins predict consistency well (AUROC well above 0.5), better than the classifier softmax and saturation | AUROC near 0.5, or saturation / softmax better |
| H4 | CALM calibration gives valid, non-trivial guarantees here | Violation rate above ε, or the calibrated threshold barely exits early |
| H5 | The margin certificate holds deterministically and certifies a useful fraction | Any violation (bug), or a negligible certified fraction |
| H6 | Single-pass multi-exit training (CALM Eq. 6) costs less than two-pass `sp_mixed` and keeps full-cost accuracy | Full-cost mAP clearly below the baseline |

Protocol: every choice is made on the VAL split (150 held-out training identities); calibration uses unlabeled
queries; the test split is used once at the end.
