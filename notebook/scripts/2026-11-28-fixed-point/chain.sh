#!/usr/bin/env bash
# Fixed-point experiment (2026-11-28), run from the repo root on lgn9 inside tmux:
#   bash scratch/fx/chain.sh 2>&1 | tee scratch/fx/chain.log
# Waits for the three GELU-free pretrains (humnet-long-{relu,relu16,hsw}-pretrain), then for
# each: the deployed model's mic fine-tune in float (-ft), the same fine-tune as int8
# quantisation-aware training (-q8), and the float fine-tune quantised as it is (-ft-ptq).
# The same two int8 runs for the GELU model that is deployed (humnet-long-gate-ft). Then
# every model is scored on the recordings (scratch/svh/e10_fixed.py).
set -u
R=scratch/fx
state() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[\"state\"])" "data/models/$1.json" 2>/dev/null; }
FT="--pipeline hum-log --mix finetune --augment room-mic-gate --keep last --patience 0 --external all --steps-per-epoch 100 --batch-size 32 --lr 5e-4 --val-examples 512 --workers 16"
run() { # gpu, name, flags...
  local gpu=$1 name=$2; shift 2
  echo "== $(date '+%F %T') start $name (gpu $gpu)"
  CUDA_VISIBLE_DEVICES=$gpu scripts/train-forever.sh .venv/bin/whistle-house --data data train-detector $FT --name "$name" "$@" > "$R/$name.log" 2>&1
  echo "== $(date '+%F %T') end $name: $(state "$name")"
}
variant() { # gpu, tag (relu | relu16 | hsw)
  local gpu=$1 v=$2 pre="humnet-long-$2-pretrain"
  until [ "$(state "$pre")" = done ]; do sleep 30; done
  run "$gpu" "humnet-long-$v-ft" --aux speech --init-from "$pre" --epochs 40 &
  run "$gpu" "humnet-long-$v-q8" --aux speech --init-from "$pre" --epochs 40 --quant int8 &
  wait
  run "$gpu" "humnet-long-$v-ft-ptq" --init-from "humnet-long-$v-ft" --epochs 0 --quant int8
}
(
  variant 0 relu
  # the deployed GELU model: its fine-tune again as int8 QAT (its PTQ run is started by hand)
  run 0 humnet-long-gelu-q8 --aux speech --init-from humnet-long-room-pretrain --epochs 40 --quant int8
) &
(
  variant 1 relu16
  variant 1 hsw
) &
wait
until [ "$(state humnet-long-gate-ft-ptq)" = done ]; do sleep 30; done
echo "== $(date '+%F %T') scoring"
M=""
for t in gate-ft gate-ft-ptq gelu-q8 relu-ft relu-ft-ptq relu-q8 relu16-ft relu16-ft-ptq relu16-q8 hsw-ft hsw-ft-ptq hsw-q8; do
  [ -f "data/models/humnet-long-$t.pt" ] && M="$M $t=humnet-long-$t.pt" || echo "missing humnet-long-$t.pt"
done
OMP_NUM_THREADS=1 .venv/bin/python scratch/svh/e10_fixed.py final $M > "$R/e10_final.txt" 2>&1
echo CHAIN-DONE >> "$R/e10_final.txt"
echo "== $(date '+%F %T') done"
