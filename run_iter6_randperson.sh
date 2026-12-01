#!/usr/bin/env bash
# Iteration 3, amendment A1: RandPerson second-dataset runs (pre-registered in ITER3_PLAN.md).
# Trains on the 800 TRAIN identities (identical in every RandPerson root), 3 seeds each of sp_mixed (120 ep),
# equal-time multi-resolution (236 ep) and the single-pass baseline (120 ep); no test evaluation during training.
# Then per-query statistics on DEV and CONFIRM, and the Market-trained models on CONFIRM without retraining (G5).
# Finished runs and existing outputs are skipped; train.py and iter2_embed.py refuse to overwrite. No git operations.
#   bash run_iter6_randperson.sh >> runs3/queue_randperson.txt 2>&1
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
RP=C:/Users/user/data/RandPerson-reid
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p runs3/rp_test/dev runs3/rp_test/confirm

embed() {  # $1 checkpoint, $2 output name
  for sp in dev confirm; do
    [ -f "runs3/rp_test/$sp/$2.npz" ] || $PY iter2_embed.py --data "$RP/$sp" --ckpt "$1" --split test \
      --out "runs3/rp_test/$sp/$2.npz" | tail -1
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
  run rp_sp_s$s --seed $s --sd-mode mixed
  run rp_mres236_s$s --seed $s --train-res-random --epochs 236
  run rp_base_s$s --seed $s
done

echo "=== G5: Market-1501-trained models on RandPerson CONFIRM $(date)"
for s in 0 1 2; do
  for m in runs/base_s$s runs/sp_mixed_s$s runs2/final_mres236_s$s; do
    n=mk_$(basename $m)
    [ -f "runs3/rp_test/confirm/$n.npz" ] || $PY iter2_embed.py --data "$RP/confirm" --ckpt "$m/last.pth" --split test \
      --out "runs3/rp_test/confirm/$n.npz" | tail -1
  done
done
echo "=== randperson done $(date)"
