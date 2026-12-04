# RESEARCH_LOG.md — explained record of the project

Purpose: everything needed to reproduce and defend this research, written to be read from the top by someone
new to the area. `PROGRESS.md` is the short status, `PROGRESS_LOG.md` the terse chronological record (exact
commands, full tables). This file explains the *why*: concepts, maths, the reasoning behind each experiment,
what was expected, what happened, and what it means. Newest entries are at the bottom.

All numbers are from runs on this machine (RTX 5080) unless marked as an estimate.

---

## Part 1. The concepts, from the ground up

### 1.1 What person re-identification is
A camera network sees the same person from different cameras. Re-identification (re-ID) is a *retrieval*
task: given one cropped image of a person (the **query**), rank a large set of other crops (the **gallery**) so
that crops of the same person from *other cameras* come first.

The network is not a classifier at test time, because test identities were never seen in training. Instead it
maps each image to a vector (an **embedding**, 384 numbers for our model). Two images are compared by the
cosine similarity of their embeddings: `cos(a, b) = a·b / (|a||b|)`. Training has to make embeddings of the
same person close and of different people far apart.

### 1.2 Dataset: Market-1501
- 1,501 identities, 6 cameras. Train: 12,936 images of 751 identities. Test: 3,368 queries of 750 other
  identities, and 19,732 gallery images (15,913 after dropping "junk" detections; "distractor" images stay).
- Protocol: for each query, gallery images of the same person **from the same camera** are ignored (finding the
  same frame sequence is trivial and not what re-ID is about).

### 1.3 Metrics
- **Rank-1 (R1):** percentage of queries whose top-ranked gallery image is the right person.
- **mAP (mean average precision):** for one query, walk down the ranked list; each time a correct image
  appears at position `p` as the `i`-th correct one, record the precision `i / p`; the average of these is the
  AP of that query. mAP is the mean over all queries. Rank-1 only cares about the first hit; mAP rewards
  ranking *all* images of the person early, so it is the stricter and more informative number. We report mAP
  as the main metric.
- **Cost metrics** (the thesis of this project is accuracy *per unit of cost*): GFLOPs (billions of
  multiply-adds for one image), measured latency, training GPU-hours, peak GPU memory, fraction of labelled
  identities used.

### 1.4 The model: a Vision Transformer (ViT-S/16)
- The 256x128 image is cut into 16x16-pixel patches: 16 rows x 8 columns = **128 patch tokens**. Each patch is
  linearly projected to a 384-dimensional vector. A learned **class token** (CLS) is prepended: 129 tokens.
- 12 transformer blocks follow. Each block does (a) **self-attention**, where every token looks at every
  other token, and (b) an **MLP** applied to each token separately.
- The output CLS vector is the image feature `f`.
- Cost. With `N` tokens of width `D` (384) and MLP hidden width `4D`, one block costs about
  `4·N·D²  +  2·N²·D  +  2·N·D·4D` multiply-adds (query/key/value/output projections; the two attention matrix
  products; the MLP). Summed over 12 blocks plus the patch projection this gives **2.93 GFLOPs** at 129 tokens.
  This is the formula in `common.py: vit_gflops`. It is an analytic estimate, not a profiler measurement.
  The key point: cost falls at least linearly with `N`. Fewer tokens = cheaper network.
- Weights start from an ImageNet-pretrained checkpoint (timm `vit_small_patch16_224`, augreg, ImageNet-21k then
  1k). No person-specific pretraining, no external teacher: that is the "no extra data" constraint.

### 1.5 The re-ID head and the losses (standard "bag of tricks" recipe)
- **BNNeck:** `f` goes through a BatchNorm layer giving `b = BN(f)`. A bias-free linear classifier over the 751
  training identities sits on `b`. At test time `b` (L2-normalised) is the embedding. The reason for the neck:
  the two losses below want different geometry (triplet wants free Euclidean distances, cross-entropy wants
  features on a normalised hypersphere); putting BN between them lets each loss act on its preferred space.
- **Identity loss** (on the classifier output): cross-entropy with label smoothing 0.1,
  `L_id = -Σ_c q_c log p_c`, where `q` puts 0.9 on the true identity and spreads 0.1 over all classes. Smoothing
  stops the network becoming over-confident on 751 identities it will never see again.
- **Batch-hard triplet loss** (on `f`): for each image `a` in the batch take its *farthest* same-identity image
  `p` and its *closest* different-identity image `n`: `L_tri = mean( max(0, d(a,p) - d(a,n) + 0.3) )`, `d` =
  Euclidean distance, margin 0.3. It directly trains the ranking the test needs.
- **PK sampling:** each batch has P=16 identities x K=4 images = 64 images, so every image has positives and
  negatives in its batch (required by the triplet loss).

### 1.6 Token reduction
Many patches are redundant (background, repeated clothing texture). Token reduction removes tokens part-way
through the network so later blocks are cheaper. We reduce at three places, inside blocks 4, 7 and 10, after
attention and before the MLP. `keep` is the fraction of patch tokens kept at each of the three points:

| keep | patch tokens after blocks 4 / 7 / 10 | GFLOPs | saving |
| --- | --- | --- | --- |
| 1.0 | 128 / 128 / 128 | 2.93 | 0% |
| 0.8 | 103 / 83 / 67 | 2.22 | 24% |
| 0.7 | 90 / 63 / 45 | 1.92 | 34% |
| 0.6 | 77 / 47 / 29 | 1.68 | 43% |
| 0.5 | 64 / 32 / 16 | 1.46 | 50% |

Rules implemented in `common.py` (all our own implementations):
- **merge** (ToMe-style bipartite soft matching). Split the patch tokens alternately into sets A and B. For
  every A token find its most similar B token (cosine similarity of the attention *key* vectors, which
  summarise what the token is "about"). Take the `r` most similar pairs and average each pair into one token,
  weighted by how many original patches each already represents (its `size`). Information is blended, not
  thrown away. Afterwards attention adds `log(size)` to its logits ("proportional attention") so a token
  standing for 4 patches counts 4 times.
- **cls_attn** (EViT-style): keep the patches the class token attends to most. `cls_attn_fuse` additionally
  appends one token that is the attention-weighted average of the dropped ones (EViT's "fused token").
- **random**: keep a random subset. A control: any clever rule must beat it.
- **cls_attn_low**: keep the *least* attended patches. A diagnostic only.

### 1.7 Symmetric vs asymmetric retrieval, and "drift"
- **Symmetric:** query and gallery both encoded with reduced tokens.
- **Asymmetric:** the gallery is encoded **once, with all tokens** (done offline, cost amortised), and only the
  query, which must be encoded live and possibly on a weak device, uses reduced tokens.
- For asymmetric retrieval to work, the reduced-token embedding of an image must land near its full-token
  embedding. We measure this as **q_cos**: the mean cosine similarity between each query's reduced and
  full-token embeddings. 1.0 = identical. Low q_cos = the embedding has *drifted* into a different part of
  the space, and comparisons against a full-token gallery degrade.

### 1.8 The proposed method: token-budget self-distillation (TBSD)
One network trained so that its embedding at *any* token budget stays in the same space as its full-token
embedding. Every training step runs the same batch twice through the same weights:
1. full tokens → `f, b, logits`; losses `L_id + L_tri`;
2. merged tokens with `keep` drawn at random from {0.5, 0.6, 0.7, 0.8, 0.9} → `f', b', logits'`; losses
   `L_id' + L_tri'` plus a distillation term.

Total loss: `L = L_id + L_tri + L_id' + L_tri' + λ · mean(1 − cos(b', stopgrad(b)))`, `λ = 1`.
- "Self-distillation": the teacher is the network's own full-token pass; there is no second model.
- `stopgrad` (`.detach()` in code): gradient flows only into the reduced pass, so the cheap embedding is pulled
  to the expensive one and not the other way round.
- The distillation is on the BNNeck embedding `b`, not on class logits, because `b` is what retrieval uses and
  because prior work (PAT, ICCV 2023) reports logit-level self-distillation hurting re-ID generalisation.
- Cost: two forward/backward passes per step, about 1.85x the training time and 3.1 GB instead of 1.8 GB VRAM.
  Inference cost is unchanged: one network, any budget.

### 1.9 Training recipe (identical for every run unless stated)
ViT-S/16, input 256x128, batch 64 (P16xK4), 202 iterations per epoch, **120 epochs = 24,240 iterations**.
SGD, momentum 0.9, peak learning rate 0.008, weight decay 1e-4. Learning rate rises linearly from 1% over the
first 5 epochs (warm-up, protects the pretrained weights from large early gradients), then follows a cosine
curve down to 0.2%. Augmentation: horizontal flip, pad 10 + random crop, random erasing (p = 0.5). Mixed
precision (16-bit floats where safe) for speed and memory. Evaluation every 20 epochs with full tokens.
Seeds: every configuration that carries a claim is run with seeds 0, 1, 2; we report mean ± standard
deviation, and a difference smaller than the seed spread is not treated as a result.

---

## Part 2. Experiments so far, in order: question → expectation → result → what we learned

mAP in %. "full gal." = asymmetric (full-token gallery); "red. gal." = symmetric.

### E1. Baseline and its token-reduction sweep (3 seeds)
- **Question:** how good is the plain model, and how fast does accuracy fall when tokens are removed from a
  model that was never trained for it?
- **Expectation:** mAP in the 80s; graceful decline with merging.
- **Result:** 84.45 ± 0.49 at full tokens. Merge keep 0.8: 83.70; 0.7: 82.50; 0.6: 79.99; **0.5: 68.56 ± 1.14**
  (full gal.), 59.60 (red. gal.). q_cos at 0.5 = 0.733.
- **Learned:** (a) the kit is sound (sanity range met). (b) The original hypothesis H1 ("asymmetric retrieval is
  the hard case") was wrong as stated: the asymmetric number is *higher* than the symmetric one at every budget,
  because a full-token gallery is simply a better gallery. The real problem is drift of the query embedding
  (q_cos falls to 0.73). H1 was reframed accordingly. (c) Below keep 0.6 an untrained-for-it model collapses.

### E2. TBSD (3 seeds)
- **Question:** does TBSD remove the drift without hurting full-token accuracy?
- **Result:** full tokens 83.95 ± 0.13 (baseline 84.45); keep 0.5: **81.98 ± 0.18** full gal. (+13.4),
  80.26 ± 0.13 red. gal. (+20.7); q_cos 0.944. Training 0.41 GPU-h vs 0.22.
- **Learned:** the robustness gain is far outside seed noise. It costs about 0.5 mAP at full tokens (lower in
  all three seeds) and 1.85x training time. One set of weights now serves every budget from 2.93 down to
  1.46 GFLOPs with at most a 2-point loss.

### E3. Equal-GPU-hour baseline (216 epochs; seed 0 done, seeds 1–2 in phase B)
- **Why:** TBSD uses 1.85x the training compute. A fair comparison gives the baseline the same compute
  (216 epochs ≈ 0.36–0.40 GPU-h). Otherwise any gain could be "just trained longer".
- **Result (seed 0):** 85.28 at full tokens (+1.3 over TBSD), but 69.02 at keep 0.5.
- **Learned:** longer training buys full-token accuracy, not budget robustness. Honest framing: at matched
  compute TBSD gives up ~1.3 mAP at full tokens and gains ~13 at half the compute.

### E4. Is it the distillation, or just training at several budgets? (3 seeds, `--sd-weight 0`)
- **Why:** an ablation removes one ingredient to measure its contribution. Here `λ = 0`: the reduced pass still
  has its own identity and triplet losses, but nothing explicitly ties `b'` to `b`.
- **Result:** keep 0.5: 80.56 ± 0.06 (full gal.) vs TBSD 81.98 ± 0.18; red. gal. 78.31 vs 80.26; q_cos 0.902 vs
  0.944. Full tokens 83.71 ± 0.20 vs 83.95 ± 0.13.
- **Learned:** multi-budget training alone delivers +12.0 of the +13.4. The distillation term adds a real but
  modest +1.4 / +1.9 at the lowest budget (many standard deviations) at no extra cost. **The paper cannot claim
  distillation as the main source of the gain.** The defensible claim is: training one ViT across token
  budgets yields mutually compatible retrieval embeddings, and embedding self-distillation tightens it further.

### E5. Why is TBSD ~0.5 lower at full tokens? BNNeck hypothesis (3 seeds, `--sd-bn nostat`)
- **Background:** BatchNorm normalises with the statistics of the current batch during training and keeps a
  running average of them for test time. In TBSD both passes go through the same BN, so its running average
  mixes full-token and reduced-token features, while the test uses full tokens only. A mismatch between
  training and test statistics is a classic source of small accuracy losses.
- **Test:** during the reduced pass set the BN momentum to 0, so the running average is built from the
  full-token pass only (`train.py`, `--sd-bn nostat`). Verified on synthetic data that the running mean is then
  bit-identical before and after the reduced pass.
- **Result:** 83.83 ± 0.20 vs 83.95 ± 0.13 at full tokens; identical within noise at every budget.
- **Learned (negative result):** stat mixing is not the cause. Since the no-distillation variant shows the same
  deficit (83.71), the cost comes from the reduced pass's own identity/triplet gradients competing for the same
  weights: a capacity trade-off, not a bug. Negative results are kept, not hidden.

### E6. Which tokens matter? Selection diagnostics (3 seeds, evaluation only)
- **Why:** on seed 0, keeping the most-attended tokens (the standard EViT idea) was *worse* than keeping random
  tokens. That is surprising enough to be either a bug or a finding, so it had to be tested.
- **Three checks:** (1) 3 seeds instead of 1; (2) add EViT's fused token, which our first version lacked;
  (3) invert the rule: if attention were meaningless, keeping the least-attended tokens would do equally well.
- **Result (baseline checkpoints, keep 0.7, full gal.):** random 77.99 ± 0.61; cls_attn 72.66 ± 3.29;
  cls_attn_fuse 73.82 ± 2.99; cls_attn_low 37.62 ± 6.26. With a reduced gallery, cls_attn and random are within
  noise at keep 0.8 and 0.7.
- **Learned:** not a bug (inverse is far worse, so attention is informative); the fused token explains only
  ~1 mAP; attention-based selection still loses to random for a full-token gallery and has 3–8x the seed
  variance. A plausible reading: attention keeps a *biased* subset (a few salient parts), which changes the
  embedding more than an unbiased sample of the whole body, and drift is what hurts against a full-token
  gallery. This is our own implementation, not the official EViT code, and the mechanism is unproven.

### E7. Does the GFLOPs saving turn into real speed? (`bench_latency.py`)
- **Why:** GFLOPs are a paper quantity; the thesis is about real cost.
- **Result (merge keep 0.5 vs full, ms per image):** GPU batch 256: 0.062 vs 0.111 (1.78x faster). CPU batch 8:
  6.2 vs 11.1 (1.78x). CPU batch 1: 11.9 vs 16.3 (1.37x). **GPU batch 1: 8.5 vs 6.0 (slower).**
- **Learned:** a ViT-S on this GPU at batch 1 is limited by fixed per-operation overhead, not arithmetic, and
  the matching step of merging adds operations. Token reduction pays off for throughput (large batches) and on
  CPU, which is the low-resource deployment case. The paper must report this and not imply GFLOPs = speed.

### E8. Low data, 25% of identities (seed 0 only so far; 3 seeds at 10/25/50% in phase C)
- **Question (H3):** does TBSD act as a regulariser when labels are scarce?
- **Result:** full tokens 71.6 (baseline) vs 70.0 (TBSD); keep 0.5: 51.2 vs 66.4.
- **Learned so far:** no sign of a regularisation benefit; budget robustness survives with few labels.

### Novelty position after two rounds of search (abstract-level, about 20 searches)
Closest prior work: **SFSC (CVPR 2023)** trains one CNN whose sub-networks of different *width* give mutually
compatible features; asymmetric-retrieval papers (CSD 2022, D3still 2024) distil a small query network toward a
large gallery network (two models); SUReID, AMG, SRE-Merge, TE-VMamba reduce tokens in re-ID at one budget with
query and gallery treated the same; SiT/ToCom train multi-budget ViTs for *classification*. No paper was found
that trains one ViT across *token* budgets for cross-budget-compatible *retrieval* embeddings and evaluates
asymmetric re-ID. Novelty is rated moderate: a new instance of a known idea (self-compatible budgets), with new
evidence (drift analysis, cost accounting, ablations).

---

## Part 3. Session notes (chronological, explained)

### 2026-11-15, power outage
At about 12:33 the power failed during `tbsd_bnns_s0`. `train.py` writes a checkpoint after every epoch by
saving to `ckpt.pth.tmp` and then renaming it over `ckpt.pth`. A rename is atomic: the file is either the old
complete checkpoint or the new complete one, never half-written. That is why the checkpoint at epoch 94 was
valid. It stores the weights, the optimizer's momentum buffers (SGD's running average of past gradients;
without them the first steps after resume would behave differently), the mixed-precision loss scale, the
iteration counter (which determines the learning rate on the schedule) and all random-number-generator states
(so batches and augmentations continue the same sequence). Resuming re-ran only epochs 95–120. Loss: under
12 seconds of training. The queue script now also commits and pushes each run's metrics as soon as it finishes.

### 2026-11-15, phase B part 1: fixed-budget training control (E9, 3 seeds, `fix50_s0..2`)
- **Question:** if the deployment budget is known in advance (say keep 0.5), is it not simpler and cheaper to
  train a model only at that budget? A reviewer will ask this. It is also the test of H4 (does training with
  fewer tokens cut training cost?).
- **Setup:** same recipe as the baseline, but the single training pass uses merging at keep 0.5
  (`--train-mode merge --train-keep 0.5`): 1.46 GFLOPs per image in training instead of 2.93. No second pass,
  no distillation. Batch 64, 120 epochs, 24,240 iterations, same losses.
- **Expectation:** best-in-class at keep 0.5 (it specialises there), weak at full tokens (never saw them),
  and roughly half the training time.
- **Result (mean ± std, 3 seeds):**

  | | GPU-h | peak VRAM | full tokens | keep 0.5, full gal. | keep 0.5, red. gal. |
  | --- | --- | --- | --- | --- | --- |
  | Baseline | 0.22 | 1.81 GB | 84.45 ± 0.49 | 68.56 ± 1.14 | 59.60 ± 1.12 |
  | Fixed-budget (keep 0.5) | 0.24 | 1.13 GB | 80.68 ± 0.45 | 79.24 ± 0.39 | 78.45 ± 0.42 |
  | TBSD | 0.41 | 3.09 GB | 83.95 ± 0.13 | 81.98 ± 0.18 | 80.26 ± 0.13 |

- **Two expectations failed, and both are informative.**
  1. *The specialist is not the best at its own budget.* At keep 0.5 with both sides reduced, its home setting,
     it reaches 78.45; TBSD reaches 80.26 (+1.8, about four standard deviations). So the full-token pass in TBSD
     is not only there to keep full-token accuracy: learning from all 128 patches gives the shared weights
     better features, and the reduced pass inherits them. This supports the method beyond "robustness".
  2. *Training with half the tokens was not faster* (0.24 h vs 0.22 h). At batch 64 a ViT-S on this GPU is
     bound by per-operation overhead and data loading, not arithmetic, and merging adds operations (the same
     effect as the batch-1 latency result in E7). It did cut peak memory by 38% (1.13 vs 1.81 GB).
     **H4 is not supported in wall-clock time at this batch size**; the memory saving is the only cost benefit.
- **Where the specialist does win:** it is flat across budgets (80.68 → 79.24) and costs 0.24 GPU-h, 59% of
  TBSD's. At equal training compute it is the cheapest route to a decent low-budget model. TBSD is better at
  every budget but costs 1.7x as much to train. That trade-off must be stated in the paper.

### 2026-11-15, phase B part 2: equal-GPU-hour baseline, 3 seeds (E3 completed, finished 18:23)
Same as E3 with seeds 1 and 2 added, so the fairness control has 3 seeds like everything else. 216 epochs =
43,632 iterations; 0.36 / 0.40 / 0.38 GPU-h. Expected: full tokens about 85, keep 0.5 about 69. Met.

| keep | GFLOPs | Baseline 216 ep | TBSD | TBSD − baseline |
| --- | --- | --- | --- | --- |
| 1.0 | 2.93 | 85.11 ± 0.15 | 83.95 ± 0.13 | −1.16 |
| 0.8 | 2.22 | 84.48 ± 0.15 | 83.89 ± 0.13 | −0.59 |
| 0.7 | 1.92 | 83.42 ± 0.12 | 83.70 ± 0.12 | +0.28 |
| 0.6 | 1.68 | 81.08 ± 0.16 | 83.29 ± 0.13 | +2.21 |
| 0.5 | 1.46 | 69.76 ± 0.73 | 81.98 ± 0.18 | +12.22 |

(mAP, full-token gallery. Reduced gallery at keep 0.5: 60.38 ± 0.94 vs 80.26 ± 0.13. q_cos 0.729 vs 0.944.)

**Learned:** more epochs improve the model at the budget it was trained on and leave drift untouched (q_cos
0.73 either way). There is a crossover near 1.9 GFLOPs: above it the long baseline wins by up to 1.2 mAP, below
it TBSD wins by up to 12. The defensible claim is a trade, not dominance: at matched training compute TBSD
pays ~1.2 mAP at full cost to stay within 2 mAP of its own full-token score down to half the compute.

### 2026-11-15, phase C: low-data runs (E8 extended; started 18:27)
- **Question (H3):** does TBSD regularise when labelled identities are scarce?
- **Setup:** `--id-fraction` 0.10 / 0.25 / 0.50 → 75 / 188 / 376 identities with all their images (about 1,300 /
  3,200 / 6,500 images; 20 / 49 / 101 iterations per epoch), 120 epochs, baseline and TBSD, seeds 0–2. The
  subset is drawn with the run's seed, so the spread across seeds includes the choice of identities.
  The classifier has as many outputs as identities in the subset; everything else is unchanged.
- **Expectation:** steep fall in accuracy with fewer identities for both; TBSD slightly below the baseline at
  full tokens (no regularisation benefit); low-budget advantage persists.


---

# Part 4. Direction review, literature pass and mechanism (2026-11-15 evening)

## 4.1 What changed in how we work
The user reviewed the project and set the priorities: the goal is an evidence-supported gap and our own
justified method, not a trained model; TBSD is an exploratory probe; literature must be read in full, with
verified metadata; the direction should follow the evidence. Everything below follows from that.

## 4.2 Low-data result (E10: does TBSD regularise when identities are scarce?)
- **Expectation written before the runs:** TBSD slightly below the baseline at full tokens; low-budget
  advantage persists.
- **Result (3 seeds):** full-token mAP baseline / TBSD = 55.88 / 53.72 at 10% of identities, 71.06 / 70.11 at
  25%, 78.66 / 77.76 at 50%. At keep 0.5: 36.96 / 49.35, 51.39 / 66.87, 59.94 / 75.30.
- **Reading:** expectation met. H3 is not supported: forcing reduced-token views to agree with full-token
  views does not act as useful regularisation. Why it might have: the reduced view is a kind of augmentation.
  Why it does not: the model already sees strong augmentation (random erasing, crops), and half of the
  gradient budget now serves a second objective.

## 4.3 What the full reads established (details and citations: LITERATURE_MATRIX.md)
Concepts first.
- **Compatible representation learning:** two encoders are *compatible* when a feature from one can be compared
  directly with a feature from the other. BCT (CVPR 2020) achieves it by applying the old model's classifier to
  the new model's features: both are then pulled towards the same class prototypes.
- **Asymmetric retrieval:** a cheap encoder for queries, an expensive one for the gallery (indexed once).
  The standard recipe (AML, CSD, D3still) is distillation from a frozen gallery model.
- **Switchable / nested models:** one set of weights, several capacities (SFSC: channel width; MatMamba: width).

What this means for us:
1. SFSC already does "one training run, several budgets, mutually compatible re-ID embeddings" on Market-1501
   and MSMT17, with CNN width as the knob. Its own *baselines* (BCT-S, Asymmetric-S) are what our multi-budget
   control and TBSD amount to. SFSC's contribution is resolving gradient conflict between sub-models.
2. D3still's feature term `L_f = sqrt(sum_i (cos(q_i, g_i) - 1)^2)` is our alignment loss. It is evaluated on
   MSMT17. Our loss is not new.
3. SUReID (token pruning + distillation for re-ID) uses a separate frozen teacher, one keep ratio per model, and
   in the text read never compares a pruned query against an unpruned gallery.
4. Not found anywhere in the texts read: token count of one ViT as the cheap-query knob.
5. D3still and Suma-Tolias use *low-resolution queries*. For a ViT, fewer pixels means fewer tokens. That is a
   baseline we had never run.

**Why the multi-budget control gives most of TBSD's gain (hypothesis consistent with the literature):** the
full and the reduced pass share one classifier. Each identity has one weight vector; both passes are trained to
align with it. That is the BCT mechanism. The cosine term then tightens per-image agreement (+1.4 mAP).
Not yet tested directly; the test is a control with separate classifiers per pass.

## 4.4 Validating our token-reduction code (E11)
- **Why:** findings measured through our own ToMe/EViT re-implementations are only as good as those
  implementations.
- **How:** read the official source; could not execute it (running downloaded code was blocked), so
  `check_reduction.py` compares against a transcription of the official functions.
- **Result:** merge output identical (max difference 0 over 80 random cases, same partition); top-k selection
  identical; fused token same direction but different length (official: attention-weighted sum; ours: average).
- **Differences that matter:** (1) official ToMe merges a constant `r` tokens in every block; ours merges a
  large fraction at blocks 4, 7, 10. At keep 0.5 our first step merges 64 of 128 tokens, the hard maximum of
  bipartite matching, so every token in one half is merged whether or not it has a similar partner.
  (2) official ToMe includes the class token in the alternating split (parity swap; immaterial).

## 4.5 Mechanism diagnostics (E12) — the experiment that changed the picture
**Question.** Why does the embedding move when tokens are reduced, and how much of that is our own doing?

**Measurements** (all with a full-token gallery; `runs/mechanism.csv`):
- `q_cos`: cosine between reduced and full query embeddings.
- `offset_frac = ||E[d]||^2 / E[||d||^2]`, `d = f_red - f_full`. If drift were one shared translation of the
  whole embedding cloud this would be 1 and a single vector would undo it.
- Three training-free corrections fitted on unlabeled training images: mean shift, per-dimension affine
  (the idea behind per-sub-model BatchNorm), and a ridge-regression linear map
  `W = (X^T X + λI)^{-1} X^T Y` (X reduced, Y full embeddings).

**Results (3 seeds, baseline model unless stated):**
1. *Shared shift is small.* `offset_frac` 0.03-0.16. Mean/affine corrections: +0.1 to +1.5 mAP. The drift is
   image-specific. Consistent with the BNNeck-statistics ablation being negative.
2. *A linear map helps a little:* 68.55 → 72.70 (3-stage merge), 77.45 → 78.65 (gradual). Most of the drift is
   not linear in the embedding.
3. *Schedule:* gradual ToMe at 1.41 GFLOPs: 77.45 ± 1.39; our 3-stage at 1.46: 68.55 ± 1.11. About half of the
   "collapse" we reported was our schedule.
4. *Depth:* halving tokens only at block 4 / 7 / 10 costs 3.8 / 1.2 / 0.2 mAP. Intuition: after an early
   reduction every later block computes on changed inputs, so the error compounds through more layers; late
   tokens are also more redundant because attention has already mixed information into the class token.
5. *Resolution:* 192x96 queries (72 tokens, 1.62 GFLOPs) 81.38 ± 0.36 with no training; 160x80 (1.12) 75.81.
   At equal cost this is above untrained merging and within about 2.4 mAP of TBSD.
   **Caveat:** Market-1501 crops are natively 128x64 and are upsampled to 256x128, so lower input resolution
   discards little real detail on this dataset. Needs a dataset with higher native resolution.
6. *Transfer:* the TBSD model, never trained on low resolution, is better there too (78.26 vs 75.81 at 1.12 G).
   Two-pass training buys robustness to *having fewer tokens* in general.
7. *Selection:* with the exact EViT fusion, class-attention top-k is still below random
   (72.93 ± 3.28 vs 78.06 ± 0.63). Its offset fraction is not larger than random's, so the "systematic bias"
   explanation is ruled out. Still unexplained. One remaining hypothesis: top-k keeps a spatially clustered
   subset while random keeps coverage; a test is top-k within spatial strata.

**What we learned.** The honest size of TBSD's advantage is about +2.4 mAP at half compute over a training-free
alternative, for 1.85x training time and about 1 mAP at full tokens. The earlier +13.4 compared against a
baseline that our own schedule had weakened. This must be stated in any report.

## 4.6 Decision and next experiment (E13, running)
ViT-B validation was moved behind a more decisive test: replace the 3-stage merged second pass with
(a) a low-resolution view, (b) gradual ToMe, (c) either at random; 3 seeds each; same budget as TBSD.
Expectations recorded before results: (a) improves low-resolution queries beyond 81.4 at 1.62 GFLOPs and trains
faster; (b) loses less at full tokens than TBSD; (c) unknown.
Candidate directions that follow from the evidence are in METHOD_CANDIDATES.md (C1 retrofit query encoder with
a frozen gallery model; C2 knob-agnostic compatibility; C3 asymmetric gradient projection; C4 drift-calibrated
schedule).


### Control diagnostics, phase M of run_iter3.sh (3 seeds; `runs/{base_e216,tbsd_nosd}_s*/mech.csv`), asymmetric mAP
| group | query setting | GFLOPs | q_cos | raw | ridge map |
| --- | --- | --- | --- | --- | --- |
| baseline 216 ep | gradual ToMe r=7 | 1.94 | 0.961 | 83.80±0.04 | 83.75±0.03 |
| baseline 216 ep | merge 3-stage 0.5 | 1.46 | 0.729 | 69.75±0.72 | 73.56±0.42 |
| baseline 216 ep | gradual ToMe r=11 | 1.41 | 0.849 | 78.97±0.12 | 79.70±0.13 |
| baseline 216 ep | low-res 192x96 | 1.62 | 0.890 | 82.06±0.19 | 82.80±0.23 |
| baseline 216 ep | low-res 160x80 | 1.12 | 0.770 | 75.72±0.51 | 78.96±0.18 |
| multi-budget, no distillation | merge 3-stage 0.5 | 1.46 | 0.902 | 80.56±0.07 | 80.56±0.16 |
| multi-budget, no distillation | gradual ToMe r=11 | 1.41 | 0.916 | 80.84±0.26 | 81.02±0.30 |
| multi-budget, no distillation | low-res 192x96 | 1.62 | 0.907 | 81.51±0.21 | 81.99±0.12 |
| multi-budget, no distillation | low-res 160x80 | 1.12 | 0.820 | 77.37±0.46 | 79.17±0.23 |

**Equal-GPU-hour reading (negative result for TBSD on Market-1501):** the 216-epoch baseline with low-resolution
queries plus the closed-form linear map reaches 82.80 at 1.62 GFLOPs and 78.96 at 1.12 GFLOPs; TBSD reaches
81.91-82.34 and 78.26-79.90 at the same costs, and is 1.16 mAP lower at full tokens (83.95 vs 85.11).
Linear interpolation at 1.46 GFLOPs (an estimate): about 80.0 raw / 81.6 with the map, vs TBSD 81.99.
Caveat: Market-1501 crops are natively 128x64; needs a higher-resolution dataset before generalising.


---

# Part 5. Pause for shutdown (2026-11-16 01:00) and where the research stands

## 5.1 What was paused and how
The user needed to shut the PC down. One run was training (`sp_mixed_s1`, epoch 59 of 120). A file named `STOP`
was created in its folder; `train.py` checks for it at every epoch boundary, saves `ckpt.pth` (written to a
temporary file and renamed, so the file on disk is never half-written) and exits with code 3; the queue script
reads code 3 as "paused" and exits without starting the next run. The run stopped after epoch 61. The
checkpoint was then loaded on the CPU and checked (156 weight tensors, all finite; optimizer state; AMP scaler;
epoch 61; step 12,322; RNG states). There is no scheduler object in this code: the learning rate is a function
of the step counter (`lr_at(step)`: 5 warm-up epochs, then cosine), so the saved step restores the schedule.
State table and exact resume commands: PROGRESS.md.

## 5.2 E13 so far: second-pass variants (INCOMPLETE: 2, 2 and 1 seeds)
**Question.** If the cheap second training pass is a smaller image or the official gradual merge schedule
instead of our 3-stage merge, do we keep the low-cost gain and lose less at full tokens?

**Setup (each run).** ViT-S/16, Market-1501 (751 identities, 12,936 images), batch 64 (16 identities x 4
images), 120 epochs x 202 iterations, SGD lr 0.008 with warm-up and cosine decay, AMP. Loss: ID cross-entropy
(label smoothing 0.1) + batch-hard triplet (margin 0.3) on the full pass and on the cheap pass, plus
`mean(1 - cos(bn_cheap, sg(bn_full)))`. Cheap pass: `lowres` = image resized to one of 224x112, 192x96, 160x80,
128x64; `merge_r` = merge r tokens in every block, r from {3,5,7,9,11}; `mixed` = one of the two at random.
Peak VRAM about 4.9 GB; 19-27 minutes per run.

**Numbers so far** (asymmetric mAP, full-token gallery; table in PROGRESS.md):
- `sp_lowres` (2 seeds): full 83.08; low-res 192x96 82.84, 160x80 82.37, 128x64 80.91; gradual r=11 79.78.
- `sp_merge_r` (2 seeds): full 84.25; gradual r=11 82.82; low-res 192x96 82.72, 160x80 79.84, 128x64 72.83.
- `sp_mixed` (1 seed): full 83.77; gradual r=11 82.11; low-res 192x96 83.46, 160x80 82.84, 128x64 81.25.

**Reading (preliminary).**
1. Both recorded expectations hold so far: (a) low-resolution training lifts low-resolution queries well above
   the untrained 81.4 at 1.62 GFLOPs and trains slightly faster than TBSD; (b) gradual-merge training loses
   less at full tokens than 3-stage TBSD (84.25 vs 83.95; baseline 84.45).
2. Each model is best on the knob it was trained with and transfers partly to the other; the mixed model is
   good on both in its one seed. That is the pattern candidate C2 predicted, but one seed proves nothing.
3. The picture against the equal-GPU-hour baseline changes. 3-stage TBSD was matched by "216-epoch baseline +
   low-resolution query + linear map" (Part 4). These variants are about 3-4 mAP ahead of that control below
   roughly 1.5 GFLOPs (82.8 vs 79.0 at 1.41 G; 82.4 vs 79.0 at 1.12 G), while still 0.9-2.0 mAP behind it at
   full tokens (85.11). So there is a real trade-off to report, not a free gain.
4. A model trained with low-resolution views scores 80.9 mAP with 128x64 queries at 0.72 GFLOPs, a quarter of
   the full cost. Hypothesis, not a finding: 128x64 is the native size of Market-1501 crops, so no image
   information is lost; the untrained model fails there (60.1) only because it has never seen that token
   layout. This makes the second dataset more important, not less.

## 5.3 Rejected or downgraded hypotheses (with the evidence)
- **H3, self-distillation as a low-data regulariser:** not supported (10/25/50% of identities, 3 seeds).
- **"Drift is a shared shift that calibration can undo":** rejected (offset fraction 0.03-0.18; mean and affine
  corrections give +0.1 to +1.5 mAP).
- **"Per-budget BatchNorm statistics cause the full-token deficit":** rejected (ablation negative).
- **"Distillation is the source of the gain":** downgraded; multi-budget training without it reaches 80.56 vs
  81.98 (the cosine term adds about +1.4).
- **"TBSD gives +13 mAP at half compute":** withdrawn; against gradual ToMe and low-resolution queries the gain
  is about +2.4, and the equal-GPU-hour control with a linear map matches it.
- **"Class-attention selection fails because of our fusion":** rejected; it is still below random with the
  exact EViT fusion.
- **"Token pruning + distillation for re-ID is our novelty":** withdrawn (SUReID, SFSC, D3still).

## 5.4 Unresolved questions
1. Does seed 2 confirm 5.2? (3 runs and half a run left.)
2. Do the resolution results survive on a dataset with higher native resolution? (Needs the user's sign-up.)
3. Why is class-attention top-k worse than random selection? (Spatial-coverage test not run.)
4. Is the multi-budget gain due to the shared classifier? (Separate-classifier control not run.)
5. Do the full and cheap gradients conflict, as SFSC reports for width? (Gradient-cosine diagnostic not run;
   decides candidate C3.)
6. Are low-resolution and gradual-merge queries faster in wall-clock terms, at batch 1 and on CPU? (Not timed.)
7. Does a frozen-gallery retrofit (candidate C1) reach the same low-cost accuracy with no full-token loss?
8. Does any of this hold for ViT-B? (Phase D not started.)

## 5.5 Next direction: the first research-iteration report
The user's priority on return is the first iteration report: about 5-6 papers compared, a defensible preliminary
gap, our own methodology, an evaluation against appropriate benchmarks; it need not be perfect or win.
Plan, in order: finish seed 2 (about 1.6 h); read Suma and Tolias in full; time the cheap-query settings; fix
the methodology (currently leaning to budget-compatible training of one ViT with gradual-merge and
low-resolution second passes, with the frozen-gallery retrofit as the alternative); write the report with the
negative results and the single-dataset limitation stated. ViT-B and the mechanism follow-ups come after the
report unless the instructor asks for them first. Checklist: PROGRESS.md.

# Part 6. Session 3 (2026-11-16 evening): resume, the resolution-asymmetry paper, latency preparation

## 6.1 Resuming
The queue was restarted with the same command as before the shutdown. The script skips a run when its final
checkpoint `last.pth` exists and otherwise calls `train.py --resume`, which reloads weights, optimizer momentum,
the mixed-precision scaler, the step counter (the learning rate is a function of the step) and the random
number generators from `ckpt.pth`. Evidence that the restore was correct: the loss continues smoothly
(2.143 at epoch 61 before the pause, 2.135 at epoch 65 after it) instead of jumping.

## 6.2 Suma and Tolias, "Large-to-small Image Resolution Asymmetry in Deep Metric Learning" (read in full)
**Why it had to be read.** Our strongest cheap-query setting is a low-resolution query against a full-resolution
gallery; this paper studies exactly that asymmetry, so the gap statement cannot be written without it.
**What it does.** The gallery network is trained normally and frozen. A copy of it (same architecture, same
starting weights) is trained without labels so that its embedding of a small image lands on the frozen
network's embedding of the large image: `(1 - cos(S(x_low), T(x_high)))^2`, plus two terms that match pairwise
similarities between augmented views. Both networks receive the same random augmentation.
CNNs (ResNet-50/18), CUB200 / Cars196 / SOP, one student per query resolution.
**What it means for us.**
1. Candidate C1 (frozen gallery model, trained cheap-query copy) is this method with a different knob. It is
   a baseline for us, not a contribution. The earlier note that "starting from the same network" set C1 apart
   from prior work was wrong.
2. Their untrained control (the teacher itself on small queries) loses 8-16 mAP at half resolution and training
   recovers most of it: the same pattern as our baseline vs `sp_lowres`. Our low-resolution finding is a
   re-ID/ViT confirmation of a known effect, not a discovery.
3. Not found in the text read: one set of weights that serves several budgets; token count (merging) as the
   knob; compatibility across two knobs at once; person re-ID; latency or training-cost accounting. They list
   joint optimisation of both sides as future work; our two-pass shared-weight training is one form of it and
   shows its price (a full-token deficit of 0.2-1.4 mAP that their frozen teacher cannot have).
**Updated gap wording (preliminary, "not found" not "does not exist"):** a single ViT whose embedding stays
compatible with its own full-token gallery under more than one cheap-query knob (gradual token merging and
input resolution), with the cost of obtaining it (training GPU-hours, full-token loss, measured latency)
accounted for against equal-budget baselines.

## 6.3 Latency script extended (not yet run for real)
GFLOPs count multiplications; they are not time. `bench_latency.py --extra` now also times the two settings the
report recommends (gradual merging r = 7, 11; low-resolution queries). The low-resolution rows include the
in-model image resize and position-embedding resampling, so they slightly overstate the cost. The smoke test
confirmed the GFLOPs column against known values. Its timings are void: by my error it also used the GPU for
about a minute while a training run was on it (an empty `CUDA_VISIBLE_DEVICES` does not hide the GPU). The real
measurement will be run once, after the queue has finished and nothing else uses the machine.

## 6.4 E13 complete: which cheap pass should the second training pass use? (3 seeds per variant)
**Question.** Train one ViT with a full pass and a cheap pass per step. Does the kind of cheap pass (smaller
image, gradual token merging, or a random choice of the two) decide under which kind of cheap *query* the model
stays compatible with its full-token gallery?
**Expectation recorded before seed 2:** seed 2 within a few tenths of seeds 0-1; ordering unchanged. Met.
**Result (asymmetric mAP; full table in PROGRESS.md).**
- Trained on resolution only: 82.4 at 160x80 but 79.6 under gradual merging (r = 11).
- Trained on merging only: 82.9 at r = 11 but 79.9 at 160x80 and 73.0 at 128x64.
- Trained on both: 83.0 at 160x80, 82.4 at r = 11, 81.5 at 128x64; full tokens 83.95.

**Interpretation.**
1. Compatibility is learned per knob. The earlier observation that robustness "transfers to a knob the model
   never saw" (TBSD at low resolution) is true but partial: the transfer is a few mAP, far from what direct
   training on that knob gives. The cosine between cheap and full embeddings shows the same thing: 0.865 at
   160x80 for the merge-trained model against 0.962 / 0.953 for the two models that saw low resolution.
2. Mixing the two families costs almost nothing on either, and on low resolution the mixed model is even better
   than the specialist (+0.5 to +0.75 mAP, about three times the seed spread). Why is not known. One guess,
   untested: the low-resolution specialist also has the lowest full-token accuracy (83.09), so its *gallery*
   embeddings are worse, and every asymmetric number inherits that.
3. How to read "better": with three seeds, a difference of two standard deviations (mixed vs merge specialist
   at r = 11: 0.5 mAP) is suggestive only. Differences of 3-4 mAP against the equal-GPU-hour baseline at
   1.1-1.4 GFLOPs are far outside the spread; +0.8 at 1.62 GFLOPs is real but small.
4. Cost honesty: the "equal-GPU-hour" baseline (216 epochs, 0.36-0.38 h) was sized for TBSD (0.41 h). The merge
   variant took 0.40-0.46 h, so it had about 15 % more GPU time; the low-resolution variant slightly less.
5. The full-token deficit did not go away: 83.95 vs 85.11 for the mixed model. This is now the main weakness of
   the method. Two candidate remedies are on file: gradient projection that protects the full-token objective
   (C3, needs the gradient-conflict diagnostic first) and the frozen-gallery student (Suma and Tolias style),
   which has no deficit by construction but needs a second set of weights.

**Decision.** The method carried into the report is the mixed variant.

## 6.5 Measured latency of the cheap-query settings (E14)
**Question.** GFLOPs count multiplications. Do low-resolution and gradual-merge queries actually run faster?
**How.** `bench_latency.py --extra`: forward pass on random input, median over repeated runs after warm-up; GPU
with mixed precision at batch 1 (one query at a time) and batch 256 (throughput); CPU at batch 1 and 8.
Run once, with nothing else on the machine.
**Expectation recorded before the run:** low resolution faster everywhere; gradual merging faster at large
batch and on CPU but slower at GPU batch 1.
**Result.** Half met. Low resolution is faster wherever arithmetic is the bottleneck (160x80: 2.67x at GPU batch
256, 1.69x at CPU batch 1) and unchanged at GPU batch 1, where one image costs about 6 ms whatever its size.
Gradual merging (r = 11) is 1.54x faster at GPU batch 256 and 2.3x **slower** at GPU batch 1 (13.9 ms).
**Why merging is slow for one image.** Each block computes a similarity matrix between two halves of the
tokens, picks the best partner for each, and scatters the merged tokens into a new tensor. For a single small
image these extra operations take longer than the attention they save, because the GPU is waiting on
per-operation overhead, not on arithmetic. The 3-stage schedule does this 3 times (8.7 ms); the gradual
schedule 12 times (13.9 ms).
**Consequence.** On Market-1501 a 192x96 query is both faster and more accurate than a merged query of similar
GFLOPs (83.60 vs 82.38 mAP for the mixed model). Token merging as "the" cheap-query knob is not supported by
our own data. The defensible statement is narrower: one model can be made compatible under both knobs at once,
and which knob to use is then a deployment choice that should be made from measured latency.

## 6.6 ViT-B/16 reference (E15, one seed)
**Question.** Do the effects seen on ViT-S appear on a larger backbone?
**Setup.** ViT-B/16 (86 M parameters, 11.34 GFLOPs at 256x128), same recipe and seed 0; baseline 0.50 GPU-hours,
TBSD probe 0.79.
**Incident.** The probe run crashed after epoch 59 with Windows error 1455. This is not a GPU error: it means
the system could not reserve more memory (RAM plus page file). Each data-loader worker on Windows is a separate
Python process; at evaluation time the two test loaders start their own workers while the training workers stay
alive, and with the larger model the total passed the limit. The run was resumed from its checkpoint with 2
workers. Worker count changes how images are read, not what the model computes.
**Result.** Baseline 86.38 mAP at full tokens, 71.51 at keep 0.5. Probe 83.68 at full tokens, 82.37 at keep 0.5.
**Interpretation.** The shape repeats (collapse without training, flat curve with it), but the full-token price
is 2.7 mAP instead of 0.5. One seed, so the size of that number is uncertain; its sign and rough magnitude are
far larger than any seed spread seen on ViT-S (at most 0.5). Not investigated: whether the ViT-S learning rate
suits ViT-B, or whether the two passes interfere more in a larger model. In accuracy per GFLOP ViT-B loses to
ViT-S here (82.4 at 5.65 G for the cheapened ViT-B against 84.45 at 2.93 G for a plain ViT-S), which settles
the backbone question for now: ViT-S.

## 6.7 Where the first iteration ends
Done: six-paper comparison with reading depths, a preliminary gap, a method (mixed two-pass training), an
evaluation against equal-budget baselines with 3 seeds, measured efficiency, a second-backbone check, and the
negative results. Written up in `REPORT_ITERATION1.md`.
Honest summary: the method works in the low-cost range (+2.7 to +4.1 mAP over the equal-GPU-hour baseline at
1.1-1.4 GFLOPs) and loses about 1.2 mAP at full cost; resolution is a better knob than merging on this dataset;
the novelty that survives is multi-knob, multi-budget compatibility in one ViT with a cost account.
What would change this picture most: a dataset with higher native resolution.

## 6.8 Frozen-gallery student (E16, 3 seeds): the prior-work-style baseline
**Question.** Our mixed model pays about 1.2 mAP at full tokens because one set of weights has to serve both
the gallery and the cheap queries. If the gallery model is frozen and only a copy of it is trained for cheap
queries (the Suma and Tolias scheme), do we get the same low-cost accuracy without that price?
**Concepts.** *Teacher*: the finished baseline; it encodes the gallery and never changes. *Student*: starts as
an exact copy; it only ever sees cheap views and is trained to output what the teacher outputs for the full
view of the same image. *Label-free*: the loss compares two embeddings of the same image, so no identity labels
are needed. *BatchNorm in eval mode*: the student's BNNeck uses the teacher's stored statistics during training,
because that is how it will be computed at test time.
**Setup.** `fg_mixed_s0-2`: ViT-S/16, teacher `base_s{seed}` (120 epochs), student 96 epochs x 202 iterations,
batch 64, SGD lr 0.008 (5 warm-up epochs, cosine), mixed precision, loss `mean(1 - cos)`, cheap view = one of
four low resolutions or gradual merging with r in {3,5,7,9,11}. 0.23-0.24 GPU-hours, 1.8 GB VRAM.
Evaluation: student queries against the teacher's gallery.
**Expectation.** Zero full-token deficit by construction; low-cost accuracy near `sp_mixed`.
**Result.** 83.68 at 192x96 (sp_mixed 83.60), 82.78 at 160x80 (83.01), 81.50 at r = 11 (82.38), 80.48 at 128x64
(81.50); full tokens 84.45 (the teacher) against 83.95.
**Interpretation.**
1. Expectation met. The simplest form of the prior-work scheme is as good as our method on the knob that
   matters most on this dataset, and better at full cost.
2. Our method keeps two things: one set of weights, and about 1 mAP on merging and on the smallest resolution.
   The second is not established with three seeds (the baseline's spread, 0.5-0.7, is inherited from its
   teachers; a paired comparison per seed would be sharper and has not been done).
3. Why the student may be weaker on the hardest views: it has no identity loss, so nothing tells it which
   differences between people matter when the cheap view cannot reproduce the full embedding exactly
   (cosine 0.89 at 128x64). Untested; adding the frozen classifier's cross-entropy (the BCT mechanism) would
   test it.
4. Cost honesty: the student epoch took 0.15 min, not the 0.11 estimated from the smoke test, so teacher plus
   student is about 0.46 GPU-hours, roughly 20 % above the 216-epoch baseline. A 75-epoch student would have
   matched the budget.
**Consequence.** The claim "single-model multi-budget training is the better way" is not supported. What the
data support is a statement about the *setting*: one cheap-query model can be made compatible with a full-cost
gallery under several budgets and two knobs at once, by either scheme, for about one extra baseline training,
and the right knob must be chosen from measured latency. Which scheme to carry forward is an open decision.

## 6.9 End of session 3 (2026-11-16 23:50): complete record

### What was done today
1. Resumed the iteration-3 queue after the shutdown; finished phase E (seed 2 of the three second-pass variants;
   9 runs in total) and phase D (ViT-B baseline and TBSD probe, one seed each; ViT-B latency).
2. Read Suma and Tolias (WACV 2023) in full; candidate C1 turned out to be their method.
3. Measured latency of low-resolution and gradual-merge queries on an idle machine.
4. Wrote the first research-iteration report, `REPORT_ITERATION1.md`.
5. Implemented and ran the frozen-gallery student baseline (3 seeds).

### Discoveries (all Market-1501, ViT-S/16, 3 seeds unless stated)
- Compatibility is learned per knob: training with one kind of cheap view does not make the model compatible
  under the other; training with both does, at almost no cost on either (Section 6.4).
- `sp_mixed` vs the equal-GPU-hour baseline with a linear map: +4.1 mAP at 1.12 GFLOPs, +2.7 at 1.41, +0.8 at
  1.62; -1.16 at full tokens.
- GFLOPs do not predict latency: a single image on the GPU costs about 6 ms at any token count; gradual merging
  makes it 13.9 ms. Low resolution gives 1.7-3.9x where compute-bound (Section 6.5).
- Resolution beats token merging on this dataset in both accuracy and speed.
- The frozen-gallery baseline ties `sp_mixed` on low resolution with no full-token loss (Section 6.8).
- ViT-B, one seed: same qualitative behaviour, full-token deficit of the probe 2.7 mAP, worse than ViT-S per
  GFLOP (Section 6.6).

### Methodological changes
- Method under study changed from 3-stage TBSD to `sp_mixed` (cheap pass sampled from gradual merging and low
  resolution), and a second scheme (`fg_mixed`) now stands beside it.
- New code paths: `train.py --teacher`, `mechanism.py --gallery-ckpt`, `bench_latency.py --extra`, `run_iter4.sh`.
- Equal-budget accounting made explicit and imperfect budgets stated (sp_merge_r +15 %, fg_mixed +20 %).
- ViT-B runs use `--workers 2`.

### Negative results and withdrawn claims (today)
- Token merging as the preferred cheap-query knob: not supported (slower and less accurate than resolution here).
- "Starting the student from the gallery network is our idea" (C1): withdrawn; it is Suma and Tolias.
- "Single-model multi-budget training beats a frozen-gallery student": not supported.
- Specialists (`sp_lowres`, `sp_merge_r`) as general solutions: rejected; they do not transfer across knobs.
- TBSD on ViT-B: full-token loss of 2.7 mAP (one seed).
- Class-attention selection is still far below random selection in every trained variant (unexplained).

### Unresolved questions
1. Which scheme is the method: `sp_mixed` or the frozen-gallery student? (Open decision for the user/instructor.)
2. Does a cross-resolution / low-resolution-query re-ID literature already cover the remaining gap? Not searched.
3. Do the resolution results survive on a dataset with higher native resolution? (Needs the CUHK03 sign-up.)
4. Why does two-pass training cost full-token accuracy, and why so much more on ViT-B? (Gradient-conflict
   diagnostic not run.)
5. Is the shared classifier what creates compatibility in `sp_mixed`? (Control not run.)
6. Would a frozen-gallery student on the 216-epoch teacher keep its low-cost numbers? (Not run.)
7. Does an identity loss through the frozen classifier close the student's gap on the hardest views? (Not run.)
8. Why is class-attention top-k worse than random? (Spatial-coverage test not run.)

### Where we stopped, and what to do first
Nothing is running and nothing is partial. The order of work for the next session is in PROGRESS.md
("What to do first when resuming"): literature search on cross-resolution re-ID and multi-budget asymmetric
retrieval first (no GPU, and it decides whether the gap survives), then the method decision, then the
experiments in the "Remaining experiments" table.

# Part 7. Session 4 (2026-11-17): literature pass that decides the gap

## 7.1 Resume check
Nothing was running or partial (no python.exe, GPU idle, no `ckpt.pth` or STOP file); local `main` equal to
`origin/main` at da52f10; `REPORT_ITERATION1.md` identical to the committed version. As recorded at the pause,
the first task was literature, because it decides whether the remaining gap survives, and it needs no GPU.

## 7.2 Why these searches
Our strongest result is that a model trained with low-resolution cheap views keeps about 83 mAP with
downsized queries against a full-resolution gallery. Three bodies of work could already cover it:
cross-resolution re-ID (a known sub-field: low-resolution queries, high-resolution gallery), multi-budget
compatible retrieval (one network, several costs), and multi-resolution ViT training.

## 7.3 What was found (details and citations: LITERATURE_MATRIX.md section F)
1. **PrunNet (arXiv 2504.11879, 2025).** One network with pruned subnetworks of 20-80 % of the weights, all
   compatible with the dense network, including a ViT-Small and Market-1501 / MSMT17, with gradient-conflict
   projection. So "one set of weights serving several compatible re-ID budgets" is closed as a gap, and our
   candidate C3 (protect the full objective by projecting gradients) is close to what it already does. It
   prunes weights, not the input, and it reports no measured speed; its authors say unstructured sparsity is
   hard to accelerate.
2. **ResFormer (CVPR 2023).** Copies of each image at several resolutions; the detached class token at the
   higher resolution teaches the one at the lower resolution. That is the training mechanism of our
   low-resolution second pass. It is used for classification and dense tasks, not for retrieval, and it never
   matches a low-resolution embedding against high-resolution embeddings of other images.
3. **Cross-resolution re-ID (RFD, arXiv 2109.07871, and the methods it lists).** Same matching geometry as
   ours, but resolution is a degradation: low-resolution images are upsampled back to the full network input
   (or super-resolved) before the network, so the query costs at least full compute. Resolution is not used to
   save compute in the work read.
4. Two direct searches for "token-reduced or low-resolution ViT queries against a compatible full-cost re-ID
   gallery" found nothing (absence of evidence only).

## 7.4 What this means (my assessment)
Every component of what we built is prior work: the mechanism (ResFormer), the alignment loss (D3still,
Suma and Tolias), one-network multi-budget compatibility (SFSC, PrunNet), the frozen gallery with a
same-architecture cheap student (Suma and Tolias). What remains, as far as the reading goes, is a setting
and an evaluation: input-side compute knobs (resolution, token count) of one ViT re-ID model for compatible
retrieval, measured in latency, against equal-budget baselines. Our own results add that resolution dominates
token merging on Market-1501 and that the prior-work-style frozen-gallery student matches our single-model
method on low resolution.

The project rule is that novelty is mandatory. On the evidence, the current work supports an empirical study,
not a method contribution. Three ways forward are written into REPORT_ITERATION1.md Section 9: (a) frame it as
an empirical study; (b) add a mechanism none of the above has, for example per-query budget selection
(spend full compute only on queries whose cheap embedding is likely to drift), which needs its own literature
check first, starting with dynamic-token ViTs such as DVT; (c) native-resolution data, where token merging
might keep information that downsizing loses. Choosing among them changes the research objective, so it is
put to the user rather than decided here.

## 7.5 Limits of this pass
- Reading depth is `FULL-S` (summarising tool) for all three papers; equations are as the tool reported them.
- PrunNet's Market-1501 numbers were not extracted.
- Only one cross-resolution re-ID paper was read in full; the claim "the query is upsampled" rests on it and on
  its own description of related methods. CRGAN, MRJL and newer cross-resolution work are leads, not reads.
- FlexiViT and NaViT were not retrieved.

# Part 8. Session 4, afternoon (2026-11-17): deadline mode, per-query cascade, final iteration-1 documents

## 8.1 Change of priorities (user, 2026-11-17)
Iteration-1 deadline is 2026-11-18. The methodology need not be entirely novel or beat existing methods; a
credited combination of existing techniques is acceptable. Time boxes: per-query budget literature <= 45 min,
extra experiments <= 2 h, evaluation-only. If the adaptive idea is not promising, keep `sp_mixed` as iteration 1
and propose adaptive selection for iteration 2. Deliverables: complete report, beginner study guide, supervisor
questions with answers. Recorded in CLAUDE.md.

## 8.2 Literature on per-query budget selection (about 15 minutes)
- RANet (CVPR 2020): sub-networks at increasing input resolution with early exits; a sample moves to the
  higher-resolution sub-network only when the softmax confidence is too low; features are reused.
- DVT (NeurIPS 2021): a cascade of ViTs with increasing token counts (e.g. 7x7 → 10x10 → 14x14), early exit by
  confidence, reuse of features and attention between stages.
- QuARI (NeurIPS 2025): query-adaptive linear transform of the embedding space; adaptive, but no compute escalation.
- iQPP (2023) and earlier work: query performance prediction for image retrieval; post-retrieval predictors
  use the similarity scores of the top results.
Reading depth: abstracts and search summaries only. Conclusion: per-sample budget selection is established for
classification; for retrieval there is no softmax, so the confidence must come from the search itself. Our
cascade is an adaptation, credited as such.

## 8.3 E17: the cascade (evaluation only, existing checkpoints, 3 seeds per model)
**Concept.** Embed every query cheaply, search, and re-embed only the least confident fraction p at full cost.
Average cost `G_c + p · G_full`. Confidence: top-1 cosine similarity of the cheap query to the gallery (low =
no gallery image matches it well). Controls: random escalation, and an oracle that escalates the queries whose
cheap embedding is furthest from their own full embedding. Comparison at equal average cost with the fixed
curve (all queries at one resolution), by linear interpolation. Whole curve reported; nothing tuned.
**Expectation recorded before running:** the signal carries information; the cascade may help the baseline
(poor cheap queries) more than `sp_mixed` (flat curve).
**Result.** The signal is oracle-quality (within 0.1 mAP of the oracle; up to +5.9 over random on the baseline).
The cascade is below the fixed curve at equal cost for every model and every p: `sp_mixed` −0.1 to −0.7,
frozen-gallery student −0.1 to −1.0, baseline −1 to −8 mAP.
**Why (the important lesson).** Two facts combine. (1) An escalated query pays the cheap pass and the full pass.
(2) The fixed-budget curve is concave: going from 128x64 to 192x96 buys most of the accuracy, going on to full
cost buys little. A cascade that starts at the cheapest point and jumps to full cost moves along a straight
line between the two ends of a concave curve (shifted right by the wasted cheap pass), so it lies below the
curve. Escalating to an intermediate budget would not help, because the cascade still starts at the weakest
point. A cascade can only win if stage-1 computation is reused (no double payment) or if the fixed curve is
not concave, i.e. data where cheap queries fail for a minority of hard images rather than mildly for all.
**Decision.** As planned: not promising in this form; `sp_mixed` remains the iteration-1 method; adaptive
selection with feature reuse moves to iteration 2. The positive part (a label-free, oracle-quality confidence
from the cheap search) is kept as a finding.

## 8.4 Final documents
- `REPORT_ITERATION1.md` rewritten as one coherent report: summary; six-paper comparison (SFSC, D3still, Suma
  and Tolias, ResFormer, PrunNet 2025, DVT) plus credited secondary work incl. 2025-2026 at abstract level;
  gap; architecture diagram; full formulation (knobs, losses, cascade, cost model); protocol (gallery 15,913
  after removing junk, corrected from the earlier "19,732"); results 6.1-6.9; fair comparison of schemes
  re-implemented in our setting; negative results; limitations; conclusions; iteration-2 plan.
- `STUDY_GUIDE.md` (beginner explanation of everything) and `SUPERVISOR_QA.md` (about 35 questions with answers).
- Total training compute of the project: 13.4 GPU-hours over 57 runs (sum of `train_hours` in `log.json`).

# Part 9. Audit before supervisor review (2026-11-22)

## 9.1 Why audit results that already reproduce
A correct table can carry a wrong sentence. We recomputed each table from per-seed files and then tested each
sentence against it. The tables held; about two dozen statements did not (`SUPERVISOR_REVIEW_AUDIT.md`).

## 9.2 The noise rule, applied consistently
**Corrected in Part 10: this section used only one of two possible std definitions.**
For two methods with 3 independent seeds, the spread of the difference is `sqrt(sd_a^2 + sd_b^2)`. For `sp_mixed`
vs the frozen-gallery student at r = 11: difference 0.88, spread `sqrt(0.27^2 + 0.54^2) = 0.61`, ratio 1.4. Our
rule requires 2, so this is a tie. It had been called "about 2 std, suggestive".

## 9.3 Why an equality check passed on code that differs
ToMe splits tokens alternately into sets A and B. With a class token, the official code splits the sequence
*including* that token, so patch 0 lands in B. We split only the patches, so patch 0 lands in A. The official
code also re-sorts the unmerged tokens, which changes the next block's split. Our check removed the class token
before calling the reference, which made the two partitions equal by construction. Lesson: a reference test
must call the reference with the arguments the real model uses.

## 9.4 Why "symmetric < asymmetric" does not prove information loss
Same-budget retrieval degrades the gallery as well as removing the compatibility requirement. A full gallery can
be so much better that asymmetric wins even when the cheap query is badly misplaced. The baseline at 128x64
shows it: a linear map lifts asymmetric mAP from 57.45 to 68.88, while same-budget mAP is 48.07. The same-budget
score is therefore no ceiling on what the cheap embedding contains.

## 9.5 What the gap became
DaRe (2018) did per-query re-ID budgets from gallery distance, MatFormer (2024) did one-ViT cheap-query
retrieval, BTNet (2023) did resolution-dependent compute with compatible embeddings. What remains is the
combination of both input knobs for ViT re-ID and its cost account: a study, not a new mechanism.

# Part 10. Correcting the audit (2026-11-22, second pass)

## 10.1 One rule, two definitions
"About 2 std" is incomplete until it says the std of what. Combined std `sqrt(sd_a^2 + sd_b^2)` assumes
independent runs. Paired std (of per-seed differences) removes noise that runs with the same seed share. For
`sp_mixed` vs the student at r = 11 they give ratios 1.4 and 2.8. Part 9.2 reported only the first, while the
paired one had been used at 192x96 to weaken a win. Choosing the definition per comparison biases the
conclusions, whichever direction it happens to favour.

## 10.2 The convention now
Compute both for every comparison: clear (both at least 2), tie (both below 2), borderline (they disagree). It
was fixed after seeing the results, so it only describes them. Borderline results need more seeds and, for
iteration 2, a rule written down before the runs.

# Part 11. Overwrite guard in train.py (2026-11-22)

Checkpoints are the only irreplaceable evidence (not in Git), and `train.py` would replace one silently. Two
decisions in the guard matter. (1) `log.json` alone blocks a run, because in a fresh clone it is all that exists
of a finished run. (2) `--resume` into a folder without results still starts fresh, because the queues pass it
for every run. The check precedes seeding and draws no random numbers, so it cannot change a training result.
A run killed before its first checkpoint needs a new `--out`; that small inconvenience is the price.

# Part 12. Iteration 2: Confident Adaptive Language Modeling (CALM) applied to cheap queries (2026-11-29)

## 12.1 Why CALM, and what it would mean here
CALM saves compute per item by stopping early when a confidence is high, and calibrates the stopping threshold so
that outputs stay consistent with the full model with high probability, using unlabeled data. For us an "item" is
a query; "stopping early" is a cheaper budget; "consistent" is a ranking that matches the full-cost query's. The
promise: spend full compute only on hard queries, with a guarantee. Iteration 1's cascade (E17) had failed, and
CALM suggested two reasons to retry: a better oracle (consistency, not drift) and reuse (depth exits).

## 12.2 First fix the protocol
Every decision this time was made on held-out training identities. The cost: validation has a small gallery, so
some numbers shift on test (break-even AUROC 0.70 vs 0.84). The direction of every finding held.

## 12.3 What we learned, in order
1. Top-1 consistency (CALM's direct analogue) is too weak: a query keeps its top-1 identity while other true
   matches slip, and mAP counts all of them.
2. With AP loss as the target, the headroom is real and **concentrated** after compatibility training: the worst
   10 % of queries hold most of the loss. So adaptivity could pay, if those queries could be found.
3. They cannot be found with what the cheap pass offers. We tried the similarity profile, the margin, embedding
   norms, flip agreement and a learned probe on the embedding itself (CALM's hidden-state classifier). None
   reached the AUROC that the break-even analysis says is needed.
4. Depth exits reuse computation, but in a ViT the early blocks know too little about identity; lower resolution
   is a far better knob on this dataset.
5. CALM's calibration is statistically sound here, but only cheap for a compatibility-trained model: its value is
   choosing a budget with a label-free guarantee, not adaptivity.
6. The margin certificate shows why rankings survive drift: most drift does not move similarities to gallery
   images, and `sp_mixed` mainly removes the part that does.

## 12.4 Negative results kept
Relational alignment (worse everywhere on VAL); intermediate escalation (pre-specified, −0.13 on test); depth
exits (−14 mAP at equal cost); exit training (−1.2 mAP at full depth).

# Part 13. A latency measurement changed a conclusion (2026-11-29, late)

Depth exits had lost clearly in GFLOPs and on the CPU. The idle-machine latency benchmark then showed the opposite
picture for one image on the GPU: there a smaller input saves nothing, because the time is launch overhead per
block, while every skipped block saves about 0.47 ms. So the knob that is worst in GFLOPs is the only one that
shortens single-image GPU latency. That produced a post-hoc hypothesis (H7): add depth exits to `sp_mixed` to
serve this regime. On validation it holds: exit 11 matches full accuracy 6 % faster, exit 9 is 23 % faster for
-1.2 mAP, and exits cost `sp_mixed` little at full depth (0.2 mAP) where they cost the plain baseline 1.2.
Lesson: "dominated" is only meaningful for a stated cost measure; GFLOPs, CPU time and GPU batch-1 latency
rank the knobs differently. The 3-seed test of H7 was interrupted by a planned shutdown (CLAUDE.md, resume steps).

# Part 14. H7 on test, and what a near-ceiling validation set hides (2026-11-30)

**What was tested.** H7 says that training depth exits into `sp_mixed` gives single-image GPU latency below
6.1 ms at little accuracy cost. Three seeds, 751 identities, test evaluated once.

**What happened.** The latency half holds: exit 10 answers in 5.16 ms (15 % faster) at 82.86 mAP; nothing else
we have gets below 6.1 ms on one GPU image. The "little cost" half fails: the same weights lose 0.78 mAP at full
depth and 1-2 mAP at reduced resolution against `sp_mixed` trained without exits. Validation had shown 0.2.

**Why validation missed it (interpretation).** The exit heads share the classifier and pull the early blocks
toward features that are already discriminative at block 3-9. That competes with what the final layers need,
the same effect seen on the plain baseline (-1.2 at full depth). On VAL (150 people, mAP about 93) every model
is near the ceiling, so a cost of under 1 mAP is compressed into noise. This is the second time VAL ranked a
sub-1-mAP choice differently from test. The lesson for iteration 3: a validation set must be hard enough to
resolve the effect sizes being decided on, or such choices must be pre-registered and confirmed on test.

**Is the adaptive predictor just starved of data?** No. With every VAL image as a query (2,360, 3.8x more),
grouped by identity, the profile model's AUROC does not move with training size (0.711-0.714) and never beats
the raw top-1 similarity it is built from. The embedding probe gains about 0.02 per doubling but stays below it.
The information needed to spot the queries that a cheap pass ruins is not in these label-free features.

**A ranking-aware training term (margin preservation), and why it failed.** The idea followed directly from the
drift analysis: if only the part of drift that lowers true matches against impostors hurts, penalise only that.
On validation it gave +0.33 at 128x64 and passed the rule written before the result. But the mechanism check
already disagreed: total drift fell 10 %, while rank-relevant drift did not fall. On test (3 seeds) the 128x64
gain was +0.15, a tie, and the term doubled the cost of CALM calibration. The likely reason (interpretation): in
a PK batch of 64 images the hardest impostor is rarely the gallery's hardest impostor, so the in-batch margin is a
weak proxy for the ranking that mAP measures. A memory bank of gallery-like negatives would be the next design, not
attempted here. The general lesson stands: a one-seed validation gain of about 0.3 is noise in this protocol.

# Part 15. Iteration 3: what sp_mixed actually improves (2026-12-01)

**Protocol first.** Iteration 2's validation split was too easy (mAP 93) to resolve sub-1-mAP choices. Since the
Market-1501 test split has been looked at many times, it is honest to call all of Market-1501 development data and
move confirmation to a dataset nobody has looked at. Uncertainty now comes from a hierarchical bootstrap: seeds
are resampled, then whole identities, because the several queries of one person are not independent evidence.
With three seeds it resolves differences of about 0.5 mAP on Market-1501.

**Symmetric versus asymmetric retrieval separates two explanations.** If a cheap query works well against the
full gallery, either the cheap embedding is good in itself (discrimination), or it lands where the full embedding
of the same person lands (compatibility). Matching cheap queries against a cheap gallery needs no compatibility,
so comparing the two settings tells them apart. Result: against the plain baseline, `sp_mixed` wins through
compatibility (the baseline's 128x64 embeddings reach only 53 mAP among themselves). Against multi-resolution
augmentation, which already makes embeddings compatible, `sp_mixed` wins by about one point everywhere, even
full-to-full. That is a better representation, not a better bridge between budgets.

**The literature already knew the second effect.** MutualNet trains one network at several widths and
resolutions per step, the full configuration with labels and the others by distillation from it, and reports that
the full network then beats both ordinary and multi-scale training. Our two-pass training is the same mechanism
applied to retrieval embeddings with resolution and token merging. One difference stands out: MutualNet gives the
small configurations no labels, `sp_mixed` does, and `sp_mixed`'s full network ends below the ordinary baseline.
The alignment-only ablation tests whether that choice is the cause.

**Gradient conflict is not the problem.** The gradients of the full pass and the cheap pass point the same way
for the whole run (cosine 0.5-0.95), so methods that project away conflicting gradients have nothing to act on.

**Adaptivity has a niche after all.** Calibrated with CALM's machinery, a cascade guarantees "at most 5 % of
queries change their top match" with 17 % less compute than the cheapest certified fixed budget, and with 41 %
less at 2 %. But it buys that consistency with slightly lower mAP per GFLOP. Consistency and accuracy are
different objectives, and per-query adaptivity serves the first, not the second.

# Part 16. Iteration 3 ablations, first look (2026-12-02, provisional)

**What was removed and why.** `sp_mixed` has three ingredients besides the two passes: identity labels on the cheap
pass, an alignment loss pulling the cheap embedding toward the full one, and a stop-gradient so the full embedding is
not pulled toward the cheap one. Each ablation removes exactly one and keeps everything else (same 120 epochs, same
cheap-budget distribution), so a difference can be attributed to that ingredient alone.

**Alignment is what makes cheap queries work.** Without it, a 128x64 query loses 1.6 mAP and merged queries 1.3,
while full queries barely change. The cheap pass's own identity loss is not enough to keep cheap embeddings where the
full ones are; the explicit pull is.

**The cheap pass's labels are what cost full accuracy.** Without them (alignment only, as in MutualNet), the full
model reaches 84.83 mAP, about 0.9 above `sp_mixed` and roughly level with the plain baseline, and the cheap budgets
lose nothing (81.57 vs 81.50 at 128x64). Iteration 1 conjectured that the cheap pass's identity gradients degrade the
full model; this is the first direct evidence. It also matches MutualNet's design choice (labels only for the full
network), which we had deviated from.

**Stop-gradient protects both ends.** Letting the alignment gradient reach the full embedding costs 1.6 at full and
about 1.2-1.7 at cheap budgets: the full embedding is dragged toward the cheap one, and the target the cheap one
chases gets worse.

**Caveats.** Two of the three groups have only two seeds; nothing has been bootstrap-tested; all of it is on the
Market-1501 test split, which is development data in this iteration. The alignment-only variant becomes a candidate
improvement only after a pre-registered confirmation on RandPerson (and MSMT17 when available).

# Part 17. The alignment-only decision (2026-12-05)

**What the three seeds show.** Taking the identity labels away from the cheap pass makes the full-cost model better
by 0.8 mAP, with an interval well clear of zero, and the benefit shrinks smoothly as the query gets cheaper: +0.70,
+0.66, +0.47, and finally -0.03 at 128x64. The labels on the cheap pass therefore buy accuracy only at the very
cheapest resolution, where the alignment loss alone cannot quite pull the cheap embedding to the full one, and they pay
for it at every other budget. The gradient logs fit this picture: the cheap pass's identity gradient is larger than
the full pass's throughout training (1.2-2.1x), so with labels the cheap pass steers most of every update, even though
the two never point in opposite directions.

**Why the variant is still not adopted.** Amendment A4 fixed, before the deciding seed, a non-inferiority margin of
0.5 mAP at 128x64 and merging. Non-inferiority means "the new variant is at most this much worse": the whole
interval's lower end must stay above -0.5. At 128x64 it ended at -0.52. The miss is tiny, within the bootstrap's own
Monte Carlo jitter, and the point estimate is essentially zero, but moving the margin or rerunning the bootstrap
after seeing the number would turn a pre-registered test into a post-hoc one. The honest record is: a variant that is
better at full cost and at every intermediate budget, tied at the cheapest budgets, and that narrowly failed its
pre-registered gate. Whether to spend about 1.4 GPU-hours confirming it on RandPerson anyway, labelled as an
exploratory deviation, is left to the user.

**What it means for the full-budget deficit.** Iteration 1's limitation was that multi-budget training cost about half
a point at full cost relative to the plain baseline. Without the cheap-pass labels that deficit disappears (+0.29,
tie) and the gap to the longer, equal-GPU-hour baseline shrinks from 1.16 to 0.37 (unresolved). The cause of the
deficit is now located: not the second pass as such, not the alignment, but supervising the cheap pass with labels.

**Stop-gradient, three seeds.** Letting the alignment gradient reach the full embedding costs 1.6 mAP at full cost and
1.2-1.6 at every cheaper budget. The full embedding is the target the cheap one is aligned to; if the target is also
allowed to move toward the cheap embedding, it gets worse, and so does everything aligned to it. Together the three
ablations give a consistent recipe: align cheap to full (P1), never the reverse (P3), and do not supervise the cheap
pass with labels unless the very cheapest budget matters most (P2).
