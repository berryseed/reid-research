#!/usr/bin/env bash
# Iteration 2, development models (seed 0, 601 FIT identities, no test evaluation). No git operations.
# Finished runs are skipped; train.py refuses to overwrite. Usage (Git Bash, project folder):
#   bash run_iter5_dev.sh /c/Users/user/data/Market-1501-v15.09.15 >> runs2/queue_dev.txt 2>&1
set -u
DATA="${1:?pass the Market-1501 root}"
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
DEV="--id-subset runs2/split_seed0.json --no-test-eval --seed ${SEED:-0}"
EX="--exits 3,4,5,6,7,8,9,10,11"
S=${SEED:-0}

train() {  # name, args...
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

for job in ${JOBS:-dbase dsp dex dspex}; do
  case $job in
    dbase) train dbase_s$S ;;
    dsp)   train dsp_s$S --sd-mode mixed ;;
    dex)   train dex_s$S $EX ;;
    dspex) train dspex_s$S --sd-mode mixed $EX ;;
    *) echo "unknown job $job" ;;
  esac
done
echo "=== all done $(date)"
