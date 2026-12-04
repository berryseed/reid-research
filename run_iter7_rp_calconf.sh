#!/usr/bin/env bash
# Iteration 3, amendment A1 (G4) and A4: embed every finished RandPerson model on the calconf root (2,000 CALIB +
# 2,000 CONFIRM queries, one shared 29,029-image gallery) with the streamed-gallery embedder (RAM-safe).
# Skips missing checkpoints and existing outputs; iter3_embed_stream.py refuses to overwrite. No git operations.
#   bash run_iter7_rp_calconf.sh >> runs3/queue_rp_calconf.txt 2>&1
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p runs3/rp_test/calconf
for ck in runs3/rp_*/last.pth; do
  [ -f "$ck" ] || continue
  n=$(basename "$(dirname "$ck")")
  out="runs3/rp_test/calconf/$n.npz"
  [ -f "$out" ] && continue
  echo "=== calconf $n $(date)"
  $PY iter3_embed_stream.py --data C:/Users/user/data/RandPerson-reid/calconf --ckpt "$ck" --out "$out" | tail -1
done
echo "=== rp calconf done $(date)"
