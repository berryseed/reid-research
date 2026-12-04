# CLAUDE.md — persistent instructions for this project

Low-resource person re-identification research (iteration 1 of a paper project).
Full background: `PROJECT_CONTEXT.md` (objectives, decisions, literature, gaps, method).
Current state and history: `PROGRESS_LOG.md` — **read it first and append to it at the end of every session.**

## Research rules (from the user and their instructor)
- Thesis: accuracy per unit of compute, labels and training time ("no money, no computation, no data").
  Every experiment and claim must be tied to cost (GFLOPs, latency, GPU-hours, peak VRAM, fraction of IDs).
- Novelty is mandatory; do not replicate papers. Proposed method: token-budget self-distillation (TBSD),
  see PROJECT_CONTEXT.md §6.1. "Token pruning + distillation for re-ID" alone is NOT novel.
- Baselines get the same compute/data budget as the proposed method (e.g. equal-GPU-hour baseline for TBSD).
- 3 seeds per configuration for paper numbers; gains inside seed noise are not results.
- Never present unverified numbers as verified. Keep "ran" separate from "wrote". Label estimates.
- Distil embeddings (BNNeck), not class logits.

## Working rules
- Do not delete existing files or recreate completed work.
- Downloading new datasets needs the user's explicit OK.
- Never interrupt, restart or modify a running training experiment (check `runs/queue_*.txt`, `nvidia-smi`).
- Keep `PROGRESS.md` (status summary: completed, results, remaining, known issues) and `PROGRESS_LOG.md`
  (chronological detail: exact commands, full tables) updated.

## Autonomy (standing instructions from the user, 2026-11-15; apply to every session)
On resume: read CLAUDE.md, PROJECT_CONTEXT.md, PROGRESS.md, experiment logs and saved checkpoints first.
- Restore the latest valid training checkpoint and continue; do not repeat completed work.
- Work autonomously until all remaining research objectives and experiments are completed.
- Do not wait for approval between routine tasks, experiments, implementation stages or debugging steps.
- Make reasonable technical decisions independently and document the reasoning (PROGRESS_LOG.md).
- Run the necessary terminal commands, install required project dependencies, modify code, run experiments.
- Monitor training progress, GPU utilisation, VRAM use and estimated completion times.
- Investigate errors, implement fixes and retry failed operations where appropriate.
- Save resumable model checkpoints regularly.
- Evaluate results objectively against the baseline. Do not fabricate results or selectively exclude
  unsuccessful experiments.
- Update PROGRESS.md continuously. Commit and push after every meaningful milestone.
- Preserve existing checkpoints, datasets and successful experimental results.
- Work within the hardware resources of the RTX 5080.
- Do not stop merely to summarise progress or to ask whether to proceed; continue to the next pending task.
- Stop and ask only for a genuine blocker: credentials, payment, destructive operations, elevated system
  permissions, or a major change to the research objective.
- When all tasks are complete, write a comprehensive final report: methodology, experimental results,
  comparisons, limitations, conclusions, potential research contributions.
- Interpretation (Claude's, not stated by the user): the earlier rule "downloading new datasets needs the
  user's explicit OK" still stands, because these instructions do not mention datasets and several re-ID
  datasets need a signed agreement. Dataset-dependent tasks are deferred and listed, not silently skipped.

## Explain everything (standing instructions from the user, 2026-11-15; apply to every session)
The user wants to be able to reproduce and defend this research independently. Never silently run commands,
modify files or run experiments. Explanations go **in the conversation**, not only in Markdown files.
- **Before** each meaningful action: what is about to be done, why it is necessary, how it serves the main
  research objective, what is expected to happen.
- **While** doing it: what the commands do; what the code being written or changed does (files, functions);
  the underlying mathematics, algorithms and concepts; the important parameters and why those values.
- **After**: what happened and what the output means; whether it met the expectation; any errors, their cause
  and the fix; what was learned; what comes next and why.
- For training experiments state: architecture, dataset, batch size, epochs, iterations, loss functions,
  hyperparameters, GPU usage, evaluation metrics, expected duration.
- Never just say something worked: explain how and why.
- Start beginner-friendly, then go deeper into the technical and mathematical detail.
- Do not wait for acknowledgement after explaining; keep working autonomously.
- Group repetitive operations, but never skip the explanation of an important technical decision.
- Maintain `RESEARCH_LOG.md` (explanatory record: concepts, reasoning, interpretation of every experiment).
  `PROGRESS_LOG.md` stays the terse chronological record (commands, tables); `PROGRESS.md` the status summary.

## Version control (standing instructions from the user, 2026-11-14)
- Git repo in this folder; private GitHub remote `origin`. The user authorised ongoing commits and pushes.
- Create a checkpoint commit (and push) **before** major code or architecture changes.
- Commit and push after every meaningful completed milestone (finished run batch, fix, new script, results).
- Descriptive commit messages: what changed and why. Verify changes work before committing.
- `.gitignore` excludes datasets, `*.pth` checkpoints, `.venv`, caches, secrets. Commit metrics (`log.json`,
  `sweep.csv`, `stdout.txt`), plots, configs and docs. Do not commit runs that are still training.
- Never force-push, rewrite history (amend/rebase/reset of pushed commits) or delete branches without approval.
- After every push, verify it succeeded (`git status -sb` shows no ahead/behind; `git log origin/main -1`).

## Environment (verified 2026-11-14)
- Windows 11 Pro, RTX 5080 16 GB, Ryzen 7 7800X3D, 16 GB RAM (RAM is the bottleneck: workers 4, drop to 2).
- Python 3.13. Project venv: `.venv` (torch 2.15.0+cu132, torchvision 0.29.2+cu132, timm, numpy, pillow, matplotlib).
  Run scripts with `.venv/Scripts/python.exe` (Bash) or `.venv\Scripts\python.exe` (PowerShell).
- Long runs (training) go in the background; log to `runs/<name>/stdout.txt`.

## Pause / resume (added 2026-11-15)
- `train.py` writes resumable `<out>/ckpt.pth` each epoch; `touch <out>/STOP` pauses at the next epoch
  boundary (exit code 3); resume = same command + `--resume`. Queue scripts pass `--resume` and stop on code 3.
  Details in README "Pausing and resuming training". Runs started before this change (all of iteration 1)
  had no mid-run checkpoints.
- To pause the project safely: STOP-file the running run (or let it finish), wait for the process to exit,
  commit/push metrics, confirm no python.exe from `.venv` is running.

## ITERATION 3 STATE (resumed 2026-12-05 04:15; queue chain RUNNING) — READ FIRST
Plan and pre-registration: `ITER3_PLAN.md` (Sections 0-5, amendments A1-A4; append dated amendments, never edit).
Log: `PROGRESS_LOG.md` sessions 9-10; reasoning: `RESEARCH_LOG.md` Parts 15-16. Iteration 2 state (below) is historical.

### 2026-12-05: resumed and A4 decided
- Chain resumed 04:15 (ablate -> randperson -> bm, one background shell); i3_alignonly_s2 resumed at epoch 12 and
  finished (0.37 h incl. both sessions). If the PC was shut down mid-chain, use the resume command below.
- **A5 (2026-12-05): the user approved rp_align on RandPerson as an exploratory deviation; MSMT17 not covered.**
- **A4 decision (pre-registered rule, Market development): sp_align NOT adopted.** alignonly - sp_mixed (3 seeds,
  `runs3/stats_alignonly_vs_sp.md`): full +0.80 [+0.39, +1.19] (passes); 128x64 -0.03 [-0.52, +0.44] (fails the
  -0.5 non-inferiority margin by 0.02); m11 +0.23 [-0.27, +0.71] (passes). Per A4 no rp_align / ms_align runs are
  made unless the user explicitly approves an exploratory deviation (offered, not yet answered).
- **All 10 ablation runs finished 04:58.** P3 supported (`runs3/stats_nosg_vs_sp.md`): no stop-gradient full -1.61
  [-2.02, -1.22] and every cheaper budget -1.2..-1.6 (all intervals exclude 0). RandPerson queue started 04:58.
- P1 supported (`runs3/stats_nosd_vs_sp.md`: 128x64 -1.60 [-2.04, -1.17]; full -0.21 tie). P2 clause 1 supported,
  clause 2 not. P4 not supported (cosines positive all run; cheap-pass gradient norm 1.2-2.1x full).
- Exploratory (development): alignonly ties the plain baseline at full (+0.29) and the 216-epoch baseline (-0.37),
  and beats mres236 at every budget (+1.02 at 128x64 to +3.61 at m11; full +2.06).
- New verified tools: `iter3_rp_analysis.py` (G2/G3), `iter3_calib.py --fixed-split` (G4),
  `iter3_embed_stream.py` (streamed gallery; needed for calconf and MSMT17), `run_iter7_rp_calconf.sh` (run after
  the chain, before G4). Run `iter3_decomp.py` on the new checkpoints after the chain (GPU timing).
- Set `PYTHONUTF8=1` before analysis scripts (cp1252 console cannot print the minus sign; files are written first).

### Pause state of 2026-12-02 (historical; superseded by the resume above)
- **Completed (last.pth + runs3/test/<run>.npz, Market test embedded once):** i3_sp_s0; i3_nosd_s0, s1, s2;
  i3_alignonly_s0, s1; i3_nosg_s0, s1. (8 of the 10 ablation runs; each 0.42-0.47 GPU-h.)
- **Interrupted (resumable):** `runs3/i3_alignonly_s2` paused cleanly after **epoch 11/120** by the STOP file
  (exit code 3, "PAUSED i3_alignonly_s2" in `runs3/queue_ablate.txt`). Checkpoint `runs3/i3_alignonly_s2/ckpt.pth`
  (weights, optimiser, scheduler, AMP scaler, RNG, epoch). STOP file already consumed. Args: Market-1501, seed 2,
  `--sd-mode mixed --sd-cheap-sup 0 --grad-cos-every 50 --no-test-eval`.
- **Queued, never started (no folders exist):** i3_nosg_s2 (last ablation run); the whole RandPerson queue
  (rp_sp, rp_mres236, rp_base x seeds 0-2, then G5 Market models on CONFIRM); the matched-budget control
  bm236_s0..2. The two waiter shells that chained them were stopped before the pause.
- **Not yet available:** MSMT17 data (user sending the signed agreement; then `make_msmt17_market.py` + streaming
  in `iter2_embed.py` + amendment A3 runs).

### Exact resume (one command, from the repo root in Bash; each script skips finished work, train.py resumes ckpt.pth)
```
cd /c/Users/user/reid-research && bash run_iter6_ablate.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs3/queue_ablate.txt 2>&1 \
 && bash run_iter6_randperson.sh >> runs3/queue_randperson.txt 2>&1 \
 && bash run_iter6_bm.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs3/queue_bm.txt 2>&1  && bash run_iter7_rp_align.sh >> runs3/queue_rp_align.txt 2>&1  && bash run_iter7_rp_calconf.sh >> runs3/queue_rp_calconf.txt 2>&1
```
Stage 2 (added 2026-12-05): `run_iter7_rp_align.sh` = amendment A5, user-approved EXPLORATORY deviation (rp_align x 3,
~1.4 GPU-h estimate); `run_iter7_rp_calconf.sh` = calconf embeddings for G4 (streamed gallery). In the running session
a watcher starts stage 2 only after the chain prints "BM DONE".
Order and estimates (ESTIMATES from measured epoch times, not verified): i3_alignonly_s2 epochs 12-120 (~0.38 h)
+ embed, i3_nosg_s2 (~0.42 h) + embed; RandPerson 9 runs + DEV/CONFIRM embeddings + G5 (~3.5-4 h);
bm236 x 3 (~1.2 h). Total about 6 GPU-hours. `&&` stops the chain if a queue pauses (exit 3).
Pause again: `touch runs3/<running run>/STOP`, wait for "PAUSED" in the queue file, confirm no python.exe.
First check on resume: `tail runs3/i3_alignonly_s2/stdout.txt` should continue at "epoch  12/120".

### After the ablations finish (analysis to run; CPU only)
- `iter3_stats.py --a runs2/iter1_test/sp_mixed_s{0,1,2}.npz --b runs3/test/i3_<abl>_s{0,1,2}.npz` for nosd,
  alignonly, nosg (P1-P3, ITER3_PLAN.md Section 2); gradient cosines from `runs3/i3_*/log.json` (`rec["grad"]`, P4);
  `iter3_decomp.py` on the new checkpoints (symmetric vs asymmetric).
- If alignonly's lead holds with 3 seeds: pre-register amendment A4 (alignment-only cheap branch = MutualNet-style
  `sp_align`) BEFORE any second-dataset run of it, then add it to the RandPerson and MSMT17 comparisons.

### Provisional ablation results (Market test = development data; seed means, asymmetric mAP; NOT bootstrap-tested)
| model (seeds) | full 256x128 | 192x96 | 128x64 | merge r=11 |
| --- | --- | --- | --- | --- |
| sp_mixed (3, iteration 1) | 83.95 | 83.60 | 81.50 | 82.37 |
| i3_sp_s0 (1, rerun, new code) | 83.57 | 83.24 | 80.89 | 81.99 |
| i3_alignonly (2: cheap pass without labels) | 84.83 | 84.35 | 81.57 | 82.71 |
| i3_nosd (3: no alignment loss) | 83.74 | 83.10 | 79.90 | 81.11 |
| i3_nosg (2: no stop-gradient) | 82.31 | 82.01 | 80.25 | 80.70 |
Provisional reading: P1 supported (alignment drives the cheap budgets, -1.6 at 128x64); P2 first clause supported
(cheap-pass labels cause the full-budget deficit, +0.9 without them) and second clause not (no loss at 128x64);
P3 supported (stop-gradient matters at every budget). i3_sp_s0 reproduces sp_mixed_s0 within 0.2-0.4.

### Protocol and data (unchanged)
- Market-1501 (all splits) is development; the iteration-2 VAL split is retired for design decisions.
  Confirmation = RandPerson CONFIRM split (and MSMT17 when it arrives). Statistics: `iter3_stats.py`
  (hierarchical bootstrap over seeds, then query identities, 95 % interval; resolves about 0.5 mAP on Market).
- RandPerson subset (Apache-2.0) at `C:/Users/user/data/randperson/` (archive + SHA-256) and Market-layout roots
  `C:/Users/user/data/RandPerson-reid/{dev,confirm,calconf}` (hard links; `make_randperson_split.py`,
  `runs3/randperson_split.json`). CUHK03's official pages are offline (mirrors not used); PRW needs a Google sign-in.
- **MSMT17: the user is sending the signed agreement.** Terms: academic use, no redistribution, no MSMT17 images in
  any publication. When it arrives: put the archive in `C:/Users/user/data/dl/`, extract to its own folder,
  `python -I make_msmt17_market.py --src <folder> --out C:/Users/user/data/MSMT17-market`, add streaming to
  `iter2_embed.py` (all test images in RAM would need ~18 GB), then the runs pre-registered in amendment A3.

### Findings so far
(1) vs equal-time multi-resolution, sp_mixed's lead is representation quality (similar symmetric, asymmetric and
full-to-full), not compatibility (`runs3/decomp_test_existing.json`); vs the plain baseline it is compatibility.
(2) MutualNet (ECCV 2020) already shows this effect for width + resolution in classification: do not claim it as new.
(3) Calibrated adaptive cascades meet a top-1 consistency guarantee with 17-41 % fewer GFLOPs than calibrated fixed
budgets, but sit about 0.2 mAP below the fixed frontier (`runs3/calib_market_fixed_vs_adaptive.md`).
(4) Full/cheap identity gradients are positively aligned all run (cos 0.5-0.95, i3_sp_s0): no gradient conflict.
(5) Provisional (above): the cheap pass's identity labels cause the full-budget deficit; alignment and stop-gradient
are both necessary.
- Fetching papers: the fetch tool intermittently refuses arxiv.org/CVF; downloading PDFs by curl was refused by the
  permission system as a workaround. Do not retry that route; ask the user for PDFs instead.

## ITERATION 2 STATE (updated 2026-11-30, session 8) — READ FIRST
Report: `REPORT_ITERATION2.md` (all sections final, including 7.2). Study note and pre-registered hypotheses:
`ITER2_CALM_STUDY.md`. Log: `PROGRESS_LOG.md` sessions 7-8; reasoning: `RESEARCH_LOG.md` Parts 12-14.
- **Nothing is running; nothing is partial.** All iteration-2 experiments are finished, tested and pushed.
- **Git:** the user authorised commits and pushes of verified milestones on 2026-11-29. Never commit a running
  run's folder (its `ckpt.pth.tmp` breaks `git add`; use `git add -- runs2 ':(exclude)runs2/<run>'`).
- **Protocol:** 601 FIT / 150 VAL training identities (`runs2/split_seed0.json`, `make_split.py`). Dev runs use
  `--id-subset runs2/split_seed0.json --no-test-eval`. Every design decision is made on VAL; finals are retrained
  on all 751 identities (3 seeds) and the test split is evaluated once (`iter2_embed.py --split test`).
  CALM-style calibration may use unlabeled test queries (label-free consistency).
  VAL is near its ceiling (about 93 mAP) and has twice mis-ranked sub-1-mAP choices: treat VAL gains < 1 mAP as weak.
- **Outputs:** iteration 2 writes only to `runs2/`. Iteration-1 `runs/` is untouched.

### Findings (details and numbers in the report)
- Per-query adaptive compute (CALM's core) does not beat fixed budgets. For `sp_mixed` the oracle headroom is
  real (+1.05 mAP at +10 % compute, test, 3 seeds), but the best label-free signal (top-1 similarity, AUROC
  0.64) is below the break-even AUROC (0.84). Signals tried and failed: margin, similarity profile, learned
  profile model, embedding norms, flip agreement, linear probe on the embedding.
- CALM's top-1 consistency is the wrong target for mAP. Use AP loss; it is concentrated after compatibility
  training (61 % of the loss in the worst 10 % of queries, test).
- CALM calibration (LTT, fixed-sequence testing, Hoeffding-Bentkus) is valid. At delta 0.05 it costs 0.80 GFLOPs
  for `sp_mixed` but 2.99 for the baseline: cheap only after compatibility training.
- Margin certificate (`s1 - s2 > 2 * drift` gives the same top-1) holds exactly but certifies about 0 %.
  Rank-relevant drift is 6-11 % of the drift norm; `sp_mixed` makes drift rank-neutral (9x) more than small (2.3x).
- Depth exits are dominated by resolution in GFLOPs and CPU time (block 3: 50.4 vs 81.5 test mAP at about 0.75 G),
  but they are the **only** knob that reduces single-image GPU latency (`runs2/latency_exits.csv`).
- Final 3-seed test: `sp_mixed` beats exactly-equal-time multi-resolution augmentation (236 ep, `final_mres236`) by
  +1.05 to +1.26 at every resolution (+3.38 under merging; all clear) and a full ViT-Tiny by +1.24 at equal query cost. It still ties iteration 1's
  frozen-gallery student.
- H7 on test (3 seeds): only partly supported. Exit 10 is 15 % faster on GPU batch 1 for -1.09 mAP, but exits cost
  0.78 mAP at full depth and 0.9-2.0 at lower resolutions (VAL showed 0.2). A latency-specific model, not an upgrade.
- Leave-one-out probe (2,360 VAL queries): learned AP-loss predictors do not improve with 3.8x data.

### Rejected (do not retry without a new reason)
Relational alignment `--sd-rel 1` (worse at every VAL budget); depth exits on the plain baseline (-1.2 mAP full);
intermediate escalation 128x64 -> 192x96 (pre-specified, -0.13 +- 0.03 on test); adaptive exit policies (below
fixed frontier; GPU exit checks cost 0.21 ms, about 45 % of a block); margin preservation `--sd-margin 1` (VAL +0.33,
test +0.15 at 128x64 = tie; doubles CALM calibration cost; rank-relevant drift not reduced).

### Incomplete experiments
- None. Remaining work needs a second dataset (user sign-up; REPORT_ITERATION2.md Section 9).

### Pitfalls met in iteration 2
- Long bash heredocs fail on quoting here: write scripts with the Write tool.
- Python `open(p, 'w')` on Windows writes CRLF; use `newline=''` for files other tools read (shell scripts).
- Never edit a queue script while bash is executing it; chain a new script instead.
- Evaluations run next to training contaminate training times: development GPU-hours in `runs2` are rough.
- All output scripts refuse to overwrite; `train.py` refuses existing runs (except `--resume` of a paused one).

## PRIORITIES FROM 2026-11-17 (user; supersede earlier novelty and scope rules where they conflict)
- **Iteration-1 deadline is 2026-11-18.** Goal: a complete, understandable, defensible first iteration,
  not a publication-ready paper. Use existing results as the foundation.
- **Revised novelty requirement:** the methodology does not need to be entirely novel, beat existing methods
  or reach state of the art. A preliminary adaptation or combination of existing techniques is acceptable if
  prior work is acknowledged accurately. Do not keep rejecting or redesigning the method in pursuit of
  absolute novelty. Worse performance than baselines is acceptable if reported fairly and explained.
- Time boxes: per-query budget selection literature <= 45 min; extra experiments <= 2 h, evaluation-only with
  existing checkpoints (no retraining). If the adaptive mechanism is not promising, keep the multi-budget
  method (`sp_mixed`) as iteration 1 and propose adaptive budget selection for iteration 2.
- Second dataset (CUHK03 etc.) is future work, not a blocker.
- Deliverables: `REPORT_ITERATION1.md` (5-6 paper comparison incl. 2025-2026, gap, method, architecture,
  maths, results, fair comparison, negative results, limitations), a beginner study guide
  (`STUDY_GUIDE.md`), supervisor questions with answers (`SUPERVISOR_QA.md`). Save and push regularly.

## State 2026-11-17 evening: ITERATION 1 COMPLETE (historical; see ITERATION 2 STATE above)
- Deliverables written and pushed: `REPORT_ITERATION1.md` (final), `STUDY_GUIDE.md`, `SUPERVISOR_QA.md`.
- The framing decision below is resolved by the user's 2026-11-17 priorities: iteration 1 = `sp_mixed`
  as a credited combination of existing techniques, evaluated against equal-budget baselines.
- Per-query cascade (`adaptive.py`, E17): oracle-quality top-1 signal but dominated by fixed budgets;
  iteration-2 work (needs stage-1 feature reuse). Iteration-2 plan: REPORT_ITERATION1.md Section 10.
- Nothing is running. Code added today: `adaptive.py`, `aggregate_adaptive.py`.

## Session 4 morning (2026-11-17): literature pass (framing decision since resolved) (details: RESEARCH_LOG.md Part 7)
- PrunNet (arXiv 2504.11879), ResFormer (CVPR 2023) and RFD (cross-resolution re-ID) read in full
  (`FULL-S`, LITERATURE_MATRIX.md section F). **Every component of our method is prior work.** Remaining
  gap (not found): input-side compute knobs of one ViT re-ID model compatible with its own full-cost
  gallery, with measured latency and equal-budget accounting = an empirical study, not a method.
- **Do not start new experiments until the user chooses the framing** (REPORT_ITERATION1.md Section 9):
  (a) empirical study, (b) a new mechanism such as per-query budget selection (read DVT and
  dynamic-token ViTs first), (c) native-resolution data (needs the CUHK03 sign-up). This is a change of
  research objective, so it is the user's call under the autonomy rules.
- Do not describe the low-resolution second pass or one-network multi-budget compatibility as new
  (ResFormer; SFSC, PrunNet).

## State at the end of session 3 (2026-11-16 23:50, PC shutdown; details: PROGRESS.md, RESEARCH_LOG.md Part 6)
- **Nothing is running and nothing is partial.** `run_iter3.sh` (phases M, E, D) and `run_iter4.sh` (phase F) are
  finished. No `ckpt.pth`, no STOP file, nothing to resume. All metrics pushed; `*.pth` local only.
- **First research-iteration report written: `REPORT_ITERATION1.md`.** Keep it in step with any new result.
- **On resume, in this order** (full list: PROGRESS.md "What to do first when resuming"):
  1. confirm the machine is idle and git is in sync;
  2. literature first, no GPU: cross-resolution / low-resolution-query re-ID with a compatible gallery; one
     query model for several budgets in asymmetric retrieval (ACD, AML, ROP); ToCom, MatMamba, ThinkingViT.
     This decides whether the remaining gap survives;
  3. raise the open method decision with the user (below);
  4. then the "Remaining experiments" table in PROGRESS.md.
- **Open decision, not settled:** `sp_mixed` (one set of weights; two-pass training, cheap pass drawn from
  gradual merging and low resolution; 83.95 full / 83.60 @1.62 G / 82.38 @1.41 G / 83.01 @1.12 G / 81.50 @0.72 G)
  versus the frozen-gallery student `fg_mixed` (prior-work style, Suma and Tolias; two sets of weights,
  label-free; 84.45 full / 83.68 / 81.50 / 82.78 / 80.48). They tie on low resolution; `sp_mixed` is about
  1 mAP ahead under merging and at 128x64 (suggestive only, 3 seeds). Do not claim `sp_mixed` beats it.
- Both beat the equal-GPU-hour baseline + linear map below about 1.7 GFLOPs (`sp_mixed` +0.8 to +4.1) and are
  below it at full tokens (85.11). Specialists (`sp_lowres`, `sp_merge_r`) do not transfer across knobs.
- Measured latency (`runs/latency_extra.csv`): low-resolution queries beat gradual merging in speed and accuracy
  on Market-1501; gradual merging is 2.3x slower than full tokens at GPU batch 1; nothing reduces single-image
  GPU latency (about 6 ms). Do not present token merging as the better knob.
- Suma and Tolias (WACV 2023) read in full: frozen gallery + same-architecture student = candidate C1. C1 is a
  baseline (now implemented), not a contribution.
- ViT-B (1 seed): baseline 86.38, TBSD 83.68 (deficit 2.7); worse than ViT-S per GFLOP. ViT-S stays main.
  **ViT-B runs need `--workers 2`** (Windows error 1455, system memory, at evaluation with 4 workers).
- To hide the GPU from a script use `CUDA_VISIBLE_DEVICES=-1`; an empty value does NOT hide it.
- Apply long documentation edits from files (Write tool + a small script), not from long inline shell heredocs.
- Budgets are only approximately equal and must be stated: 216-epoch baseline 0.36-0.38 GPU-h; `sp_mixed`
  0.35-0.44; `sp_merge_r` 0.40-0.46; teacher + `fg_mixed` student about 0.46.
- Second dataset still blocked on the user's own sign-up (CUHK03 Google Form preferred; Occluded-REID agreement).
  It now decides whether token merging has any role.

## Key decisions and results so far (details: PROGRESS.md)
- Main backbone ViT-S/16 (open question to instructor: ViT-B?). Market-1501 at `C:/Users/user/data/`.
- TBSD (merge, random keep) is the method under test. 3 seeds: 81.98±0.18 vs 68.56±1.14 mAP at keep 0.5
  (full-token gallery); full-token cost ~0.5 mAP (TBSD lower in all seeds); ~1.85x training time.
- Equal-GPU-h baseline (216 ep) gains +1.3 full-token mAP but not budget robustness.
- No-distillation control (`--sd-weight 0`) reaches 80.6 at keep 0.5: most of the gain is multi-budget training;
  distillation adds ~+1.4 (one seed). Do not claim distillation as the source of the gain without more seeds.
- **Direction (user, 2026-11-15 evening): TBSD is an exploratory probe, NOT the contribution.** Priorities:
  full-read literature (verified metadata; never infer a paper lacks a feature from its abstract), gap
  reassessment, mechanism, own justified methodology. Self-distillation and token pruning are options, not
  requirements. Finishing a queue is not finishing the research. See `LITERATURE_MATRIX.md`,
  `METHOD_CANDIDATES.md`, RESEARCH_LOG.md Part 4.
- Gap is narrow: SFSC (CVPR 2023) and D3still (CVPR 2024) already do compatible / asymmetric re-ID embeddings
  (CNN width, separate networks, resolution); our alignment loss equals D3still's feature term. Not found:
  token count of one ViT as the cheap-query knob.
- **Honest size of TBSD's gain:** our 3-stage schedule (reduce at blocks 4/7/10) weakens the baseline.
  At ~1.4-1.5 GFLOPs, asymmetric mAP: baseline 3-stage merge 68.55, gradual ToMe (`merge_r`) 77.45,
  low-resolution queries ~79.6 (interpolated), TBSD 81.99. Always compare against gradual ToMe and
  low-resolution queries, not only against the 3-stage baseline.
- Market-1501 crops are natively 128x64 (upsampled to 256x128): low-resolution results may not transfer.
- H3 (low-data regulariser) not supported at 10/25/50% of identities, 3 seeds.
- Second dataset: user approved in principle; CUHK03 (Google Form), Occluded-REID (user agreement) and MSMT17
  (request) all need the user's own sign-up. Nothing downloaded.
- Downloaded third-party code may be read but not executed (blocked by the permission system); validate
  against transcriptions (`check_reduction.py`) and say so.
- H1 reframed (asymmetric > symmetric; problem is query drift). H3 not supported (one seed).
- cls_attn selection < random selection: holds with the exact EViT fusion (`cls_attn_evit`), 3 seeds; cause
  unexplained ("systematic offset" ruled out).
- Throughput must be timed at batch >= 256 on GPU (batch 64 is overhead-bound).

## Code layout
- `common.py` data parsing (Market-1501 names), PK sampler, `ReIDViT` + token reduction
  (`none|merge|cls_attn|random`, reduction after attention of blocks 4/7/10), analytic GFLOPs, triplet, mAP/CMC.
- `train.py` baseline / low-data (`--id-fraction`) / reduced-token training / TBSD (`--sd-mode`).
- `evaluate.py` token-reduction sweep: symmetric vs asymmetric (full gallery, reduced query) mAP, CSV + PNG.
- `make_fake_market.py` synthetic data for install checks only.
- Added in session 2: modes `cls_attn_fuse|cls_attn_low|cls_attn_evit|merge_r` (`model.tome_r`), optional
  low-resolution input `model(x, mode, keep, hw)`; `train.py --sd-bn`, `--sd-mode lowres|merge_r|mixed`;
  `mechanism.py` (drift diagnostics, training-free corrections, low-res queries) + `aggregate_mech.py`;
  `check_reduction.py` (ours vs transcribed official ToMe/EViT); `bench_latency.py`; `aggregate2.py`;
  queues `run_iter2.sh` (done) and `run_iter3.sh` (phases M, E, D).
- Added in session 3: `train.py --teacher <last.pth>` (frozen-gallery student, label-free);
  `mechanism.py --gallery-ckpt` (gallery from another checkpoint); `bench_latency.py --extra` (low-resolution
  and gradual-merge rows); queue `run_iter4.sh` (phase F, done); `REPORT_ITERATION1.md`; aggregates
  `runs/sp_mechanism*.{csv,md}`, `runs/fg_mechanism*.{csv,md}`, `runs/latency_extra.csv`, `runs/latency_vitb.csv`.
- `runs/` experiment outputs (`log.json`, `last.pth`, `sweep.csv/png`).

## Sanity expectations
- Full-token ViT-S GFLOPs at 256x128 ≈ 2.93 (analytic). `keep=1.0` must equal `none`.
- Baseline ViT-S Market-1501 mAP expected (unverified) in the 80s after 120 epochs; far lower = bug.
