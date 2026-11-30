#!/usr/bin/env bash
# Iteration 2, final runs: configurations selected on VAL, retrained on all 751 training identities, 3 seeds.
# No test evaluation during training (the test split is evaluated once afterwards with iter2_embed.py).
# No git operations; train.py refuses to overwrite.
#   JOBS="sprel mres tiny" SEEDS="0 1 2" bash run_iter5_final.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs2/queue_final.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1

train() {
  local name=$1; shift
  if [ -f "runs2/$name/last.pth" ]; then echo "skip $name"; return; fi
  mkdir -p "runs2/$name"
  echo "=== train $name $(date)"
  $PY train.py --data "$DATA" --out "runs2/$name" --resume --no-test-eval "$@" >> "runs2/$name/stdout.txt" 2>&1
  local rc=$?
  if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
  [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs2/$name/stdout.txt"; return 1; }
  tail -1 "runs2/$name/stdout.txt"
}

for s in ${SEEDS:-0 1 2}; do
  for job in ${JOBS:?set JOBS}; do
    case $job in
      sprel) train final_sprel_s$s --seed $s --sd-mode mixed --sd-rel 1 ;;
      mres)  train final_mres_s$s --seed $s --train-res-random ;;
      tiny)  train final_tiny_s$s --seed $s --model vit_tiny_patch16_224 ;;
      spex)  train final_spex_s$s --seed $s --sd-mode mixed --exits 3,4,5,6,7,8,9,10,11 ;;
      spmarg) train final_spmarg_s$s --seed $s --sd-mode mixed --sd-margin 1 ;;
      *) echo "unknown job $job" ;;
    esac
  done
done
echo "=== all done $(date)"
