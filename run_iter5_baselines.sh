#!/usr/bin/env bash
# Iteration 2, missing baselines from the iteration-1 audit (seed via SEED, 601 FIT identities, no test
# evaluation, no git). dmres = single-pass multi-resolution augmentation; dtiny = ViT-Tiny at full resolution.
#   bash run_iter5_baselines.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs2/queue_base.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
S=${SEED:-0}
DEV="--id-subset runs2/split_seed0.json --no-test-eval --seed $S"

train() {
  local name=$1; shift
  if [ -f "runs2/$name/last.pth" ]; then echo "skip $name"; return; fi
  mkdir -p "runs2/$name"
  echo "=== train $name $(date)"
  $PY train.py --data "$DATA" --out "runs2/$name" --resume $DEV "$@" >> "runs2/$name/stdout.txt" 2>&1
  local rc=$?
  if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
  [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs2/$name/stdout.txt"; return 1; }
  tail -1 "runs2/$name/stdout.txt"
}

for job in ${JOBS:-dmres dtiny dsprel}; do
  case $job in
    dmres) train dmres_s$S --train-res-random ;;
    dtiny) train dtiny_s$S --model vit_tiny_patch16_224 ;;
    dsprel) train dsprel_s$S --sd-mode mixed --sd-rel 1 ;;
    *) echo "unknown job $job" ;;
  esac
done
echo "=== all done $(date)"
