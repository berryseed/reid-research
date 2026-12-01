#!/usr/bin/env bash
# Iteration 3, amendment A2: matched-budget single-pass control bm236 (3 seeds, Market-1501, 236 epochs).
# Test embedded once per run; decomposition matrix afterwards. Skips finished work; no git operations.
#   bash run_iter6_bm.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs3/queue_bm.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p runs3/test
for s in 0 1 2; do
  name=bm236_s$s
  if [ ! -f "runs3/$name/last.pth" ]; then
    mkdir -p "runs3/$name"
    echo "=== train $name $(date)"
    $PY train.py --data "$DATA" --out "runs3/$name" --resume --no-test-eval --seed $s --train-budget-mixed --epochs 236 \
      >> "runs3/$name/stdout.txt" 2>&1
    rc=$?
    if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
    [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs3/$name/stdout.txt"; exit 1; }
    tail -1 "runs3/$name/stdout.txt"
  fi
  [ -f "runs3/test/$name.npz" ] || $PY iter2_embed.py --data "$DATA" --ckpt "runs3/$name/last.pth" --split test \
    --out "runs3/test/$name.npz" | tail -1
done
echo "=== bm done $(date)"
