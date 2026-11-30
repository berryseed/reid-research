#!/usr/bin/env bash
# Iteration 2: exact equal-time multi-resolution baseline (audit item). final_mres196 had 0.30-0.37 GPU-h,
# sp_mixed 0.35-0.44 (about 20 % more), so 196 * 1.2 = 236 epochs. Same recipe otherwise
# (--train-res-random), all 751 identities, 3 seeds, no test evaluation during training; the test split is
# embedded once at the end. Finished runs are skipped; train.py refuses to overwrite. No git operations.
#   bash run_iter5_mres236.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs2/queue_final.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
for s in ${SEEDS:-0 1 2}; do
  name=final_mres236_s$s
  if [ ! -f "runs2/$name/last.pth" ]; then
    mkdir -p "runs2/$name"
    echo "=== train $name $(date)"
    $PY train.py --data "$DATA" --out "runs2/$name" --resume --no-test-eval --seed $s --train-res-random \
      --epochs 236 >> "runs2/$name/stdout.txt" 2>&1
    rc=$?
    if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
    [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs2/$name/stdout.txt"; exit 1; }
    tail -1 "runs2/$name/stdout.txt"
  fi
  if [ ! -f "runs2/final_test/$name.npz" ]; then
    $PY iter2_embed.py --data "$DATA" --ckpt "runs2/$name/last.pth" --split test --out "runs2/final_test/$name.npz" | tail -3
  fi
done
echo "=== mres236 done $(date)"
