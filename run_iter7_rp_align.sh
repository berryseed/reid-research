#!/usr/bin/env bash
# Iteration 3, amendment A5 (EXPLORATORY deviation from A4, approved by the user): sp_align on RandPerson.
# rp_align_s{0,1,2}: recipe identical to rp_sp in run_iter6_randperson.sh except --sd-cheap-sup 0 (cheap pass trained
# by alignment only). Trains on the 800 TRAIN identities, no test evaluation during training; DEV and CONFIRM npz in
# runs3/rp_test/. Finished runs and outputs are skipped; pause: touch runs3/<run>/STOP (exit 3). No git operations.
#   bash run_iter7_rp_align.sh >> runs3/queue_rp_align.txt 2>&1
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
RP=C:/Users/user/data/RandPerson-reid
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p runs3/rp_test/dev runs3/rp_test/confirm

embed() {  # $1 checkpoint, $2 output name
  for sp in dev confirm; do
    [ -f "runs3/rp_test/$sp/$2.npz" ] || $PY iter2_embed.py --data "$RP/$sp" --ckpt "$1" --split test       --out "runs3/rp_test/$sp/$2.npz" | tail -1
  done
}

run() {
  local name=$1; shift
  if [ ! -f "runs3/$name/last.pth" ]; then
    mkdir -p "runs3/$name"
    echo "=== train $name $(date)"
    $PY train.py --data "$RP/dev" --out "runs3/$name" --resume --no-test-eval "$@" >> "runs3/$name/stdout.txt" 2>&1
    local rc=$?
    if [ $rc -eq 3 ]; then echo "PAUSED $name"; exit 3; fi
    [ $rc -eq 0 ] || { echo "FAILED $name (rc $rc)"; tail -3 "runs3/$name/stdout.txt"; return 1; }
    tail -1 "runs3/$name/stdout.txt"
  fi
  embed "runs3/$name/last.pth" "$name"
}

for s in 0 1 2; do
  run rp_align_s$s --seed $s --sd-mode mixed --sd-cheap-sup 0
done
echo "=== rp_align done $(date)"
