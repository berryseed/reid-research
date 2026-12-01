#!/usr/bin/env bash
# Iteration 3: mechanism ablations of sp_mixed on Market-1501 (ITER3_PLAN.md Section 2). All 751 training identities,
# 120 epochs, no test evaluation during training; the test split is embedded once per run at the end.
# Gradient cosines logged every 50 steps (observation only). Finished runs and embeddings are skipped; train.py
# refuses to overwrite. No git operations. Pause: touch runs3/<run>/STOP; resume: rerun this script.
#   bash run_iter6_ablate.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs3/queue_ablate.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p runs3/test

run() {
  local name=$1; shift
  if [ ! -f "runs3/$name/last.pth" ]; then
    mkdir -p "runs3/$name"
    echo "=== train $name $(date)"
    $PY train.py --data "$DATA" --out "runs3/$name" --resume --no-test-eval --sd-mode mixed --grad-cos-every 50 \
      "$@" >> "runs3/$name/stdout.txt" 2>&1
    local rc=$?
    if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
    [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs3/$name/stdout.txt"; return 1; }
    tail -1 "runs3/$name/stdout.txt"
  fi
  if [ ! -f "runs3/test/$name.npz" ]; then
    $PY iter2_embed.py --data "$DATA" --ckpt "runs3/$name/last.pth" --split test --out "runs3/test/$name.npz" | tail -1
  fi
}

run i3_sp_s0 --seed 0
for s in 0 1 2; do
  run i3_nosd_s$s --seed $s --sd-weight 0
  run i3_alignonly_s$s --seed $s --sd-cheap-sup 0
  run i3_nosg_s$s --seed $s --sd-stopgrad 0
done
echo "=== ablations done $(date)"
