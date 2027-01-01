#!/bin/bash
# The benchmark and all studies on a GPU.
#
#     DATA=dataset CODE=../baselines OLINEAR=../OLinear bash scripts/gpu.sh check          do this first
#     DATA=dataset CODE=../baselines OLINEAR=../OLinear bash scripts/gpu.sh                everything, in the order of this list
#     DATA=dataset CODE=../baselines OLINEAR=../OLinear bash scripts/gpu.sh cases tables   only these parts
#     PRINT=1 bash scripts/gpu.sh ablation                                                 only prints the commands, runs nothing
#
# check         the GPU, the self checks, the data files, two training steps of every model
# benchmark     T-Mamba on 11 data sets, 4 horizons, all seeds; robustness, missing and cases use its weights
# baselines     trains the baselines for robustness and cases
# efficiency    parameters, time per step, memory, growth with the number of variates; nothing else may use the GPU meanwhile
# ablation      T-Mamba without one of its parts
# robustness    noise, missing values and spikes in the windows (after benchmark and baselines)
# missing       missing, late and silent variates: the fills of common practice against the repair (after benchmark; runs on the CPU)
# sensitivity   one hyperparameter changed at a time
# cases         forecasts of single variates (after benchmark and baselines)
# extras        synthetic series with known delays, air pressure (downloads 320 MB), rolling origins
# tables        prints what is there
#
# Results that are there are not computed again, so after an interruption the same command continues.  Settings are environment variables:
#
# DATA, CODE, OLINEAR   the folders of --data_dir, --code and --olinear, relative to this repository
# OUT                   folder for the results (results/gpu) and the weights (results/gpu/weights)
# JOBS, THREADS         trainings at the same time (4) and CPU threads of each (1): the closed form of T-Mamba is computed on the CPU
# SEEDS                 of T-Mamba in benchmark, robustness and sensitivity ("0 1 2")
# DEVICE, PYTHON        cuda, python
set -u
cd "$(dirname "$0")/.." || exit 1
DATA=${DATA:-dataset} CODE=${CODE:-../baselines} OLINEAR=${OLINEAR:-../OLinear} OUT=${OUT:-results/gpu}
JOBS=${JOBS:-4} THREADS=${THREADS:-1} SEEDS=${SEEDS:-0 1 2} DEVICE=${DEVICE:-cuda} PYTHON=${PYTHON:-python} PRINT=${PRINT:-}
W=$OUT/weights FAILED=$(mktemp)
trap 'rm -f "$FAILED"' EXIT
WHERE=(--data_dir "$DATA" --device "$DEVICE") CPU=(--threads "$THREADS")
BASE=("${WHERE[@]}" --code "$CODE" --olinear "$OLINEAR")
MODELS="OLinear S-Mamba iTransformer TimeMixer PatchTST DLinear DLinear-raw"                       # DLinear: with normalized windows, DLinear-raw: the original
TASKS="ETTm1:96 ETTm1:192 ETTm1:336 ETTm1:720 ETTm2:96 ETTm2:192 ETTm2:336 ETTm2:720 Weather:96"   # of the robustness study

line() { local a s=; for a in "$@"; do [[ $a =~ ^[A-Za-z0-9_./:,=+-]+$ ]] && s+=" $a" || s+=" \"$a\""; done; echo "${s# }"; }     # a command as it can be typed
try() {                                                                                            # one failure does not stop the others
  [ -z "$PRINT" ] || { line "$@"; return; }
  "$@" < /dev/null && return
  line "$@" >> "$FAILED"; return 1
}
start() {                                                                                          # in the background, at most JOBS of them
  [ -z "$PRINT" ] || { try "$@"; return; }
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
  try "$@" &
}
tmamba() { try "$PYTHON" scripts/benchmark.py "${WHERE[@]}" "${CPU[@]}" --jobs "$JOBS" "$@"; }

check() {
  [[ $DEVICE != cuda* ]] || try "$PYTHON" -c "import torch; print('torch', torch.__version__, [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())]); assert torch.cuda.is_available(), 'PyTorch does not find a GPU'" || exit 1
  try "$PYTHON" tests/test_tmamba.py
  try "$PYTHON" tests/test_studies.py
  [[ $DEVICE != cuda* ]] || try "$PYTHON" -c "import torch, selective_scan_cuda, mamba_ssm    # S-Mamba: without them its errors are right, but not its time and memory"
  try "$PYTHON" -m tmamba.data --data_dir "$DATA"
  try "$PYTHON" -m tmamba.train --data ETTm1 --pred_len 96 "${WHERE[@]}" "${CPU[@]}" --epochs 1 --steps 2
  for m in $MODELS; do try "$PYTHON" scripts/baselines.py $m --data ETTm1 --pred_len 96 "${BASE[@]}" "${CPU[@]}" --plan "epochs=1;steps=2"; done
}

benchmark() {
  tmamba --seeds $SEEDS --out "$OUT/benchmark.jsonl" --save_dir "$W"
}

baselines() {
  for task in $TASKS Exchange:96 ECL:96; do for m in $MODELS; do
    d=${task%:*} h=${task#*:}
    start "$PYTHON" scripts/baselines.py $m --data $d --pred_len $h "${BASE[@]}" "${CPU[@]}" --out "$OUT/baselines.jsonl" --save "$W/${m}_${d}_${h}_0.pt"
  done; done
  wait
}

efficiency() {
  measure() { try "$PYTHON" scripts/efficiency.py "$@" --pred_len 96 "${BASE[@]}" --threads 4 --skip 20 --steps 100; }
  for pass in 1 2 3; do for d in ETTm1 Weather ECL; do for m in T-Mamba OLinear S-Mamba iTransformer TimeMixer PatchTST DLinear; do
    measure $m --data $d --times 3 --out "$OUT/efficiency.jsonl"
  done; done; done
  for n in 10 25 50 100 200 400 862; do for m in T-Mamba OLinear S-Mamba iTransformer TimeMixer PatchTST; do
    measure $m --data Traffic --variates $n --times 1 --out "$OUT/scaling.jsonl"
  done; done
  for d in ETTm1 Weather ECL; do measure T-Mamba --data $d --parts --times 1 --out "$OUT/efficiency_parts.jsonl"; done
}

ablation() {
  without() { tmamba --name "$1" --set "$2" --out "$OUT/ablation.jsonl" "${@:3}"; }
  for change in "no relations|leadlag=False;exchange=False" "no selection|selection=False" "no clock|clocked=False" "no exchange|exchange=False" "no leaders|leadlag=False" \
                "no delays|delay=False" "static scan|scan='static'" "no rotation|scan='norot'" "no state|scan='none'" "no mirror|mirror=0"; do
    without "${change%%|*}" "${change#*|}" --data ETTh2 ETTm1 Weather Exchange
    without "${change%%|*}" "${change#*|}" --data Solar PEMS08 --horizons 1
  done
  for change in "no relations|leadlag=False;exchange=False" "no selection|selection=False"; do
    without "${change%%|*}" "${change#*|}" --data Solar PEMS08
    without "${change%%|*}" "${change#*|}" --data ETTh1 ETTm2 ECL Traffic PEMS04 --horizons 1
  done
  without "no state" "scan='none'" --data ECL Traffic PEMS04 --horizons 1
  without "no state" "scan='none'" --data PEMS08 --seeds $SEEDS
  without "no mirror" "mirror=0" --data ETTh1 ETTm2
  without "both carried" "carry=(True,True)" --data ETTh1 ETTh2 ETTm1 ETTm2 Weather Exchange Solar PEMS08 --horizons 1
  without "half mirrored" "mirror=1000000000" --data ETTm1 ETTm2 Weather ECL Traffic Solar PEMS04 PEMS08 --horizons 1
  without "no last year" "year=False" --data ECL Traffic                                           # elsewhere the memory does not reach the test part
}

robustness() {
  disturb() { start "$PYTHON" scripts/robustness.py $1 --data $2 --pred_len $3 --seed $4 --weights "$W/$1_$2_$3_$4.pt" "${BASE[@]}" "${CPU[@]}" "${@:5}"; }
  for task in $TASKS; do
    for s in $SEEDS; do disturb T-Mamba ${task%:*} ${task#*:} $s --out "$OUT/robustness.jsonl"; done
    for m in $MODELS; do disturb $m ${task%:*} ${task#*:} 0 --out "$OUT/robustness.jsonl"; done
  done
  for m in T-Mamba $MODELS; do disturb $m Weather 96 0 --each "$OUT/robustness_variates.jsonl"; done                                    # errors of every variate
  disturb T-Mamba Weather 96 0 --same 1 2 --each "$OUT/robustness_variates.jsonl"                                                       # the same noise in two variates
  disturb DLinear-raw Exchange 96 0 --each "$OUT/robustness_variates.jsonl"                                                             # for the case of Exchange
  for d in ETTm1 ETTm2 Weather; do disturb T-Mamba $d 96 0 --parts "$OUT/robustness_parts.jsonl"; done                                  # which part passes the noise on
  wait
}

missing() {
  for d in ETTh1 ETTh2 ETTm1 ETTm2 Weather Exchange ECL Traffic Solar PEMS04 PEMS08; do
    [[ $d == PEMS* ]] && h=48 longer=96 || h=96 longer=192
    grep -qs "\"data\": \"$d\"" "$OUT/missing.jsonl" && continue
    start "$PYTHON" scripts/missing.py --data $d --pred_len $h --weights "$W/T-Mamba_${d}_${h}_0.pt" --longer $longer "$W/T-Mamba_${d}_${longer}_0.pt" \
      --data_dir "$DATA" "${CPU[@]}" --out "$OUT/missing.jsonl"
  done
  wait
}

sensitivity() {
  for change in lr=0.00025 lr=0.0005 lr=0.002 channels=16 channels=64 channels=128 state=4 state=16 state=32 layers=2 layers=3 layers=4 \
                leaders=2 leaders=4 leaders=16 mirrored=100 mirrored=300 mirrored=3000; do
    set=${change/channels=/d_model=} set=${set/state=/d_state=} set=${set/layers=/n_layers=} set=${set/leaders=/n_leaders=} set=${set/mirrored=/mirror=}
    tmamba --data ETTh1 ETTh2 ETTm1 Weather Exchange --horizons 1 --seeds $SEEDS --name "$change" --set "$set" --out "$OUT/sensitivity.jsonl"
  done
}

cases() {
  for case in ETTm2:6 ETTm1:0 ECL:320 Exchange:7; do
    d=${case%:*} weights=()
    for m in T-Mamba OLinear S-Mamba iTransformer DLinear; do weights+=("$m=$W/${m}_${d}_96_0.pt"); done
    [ -f "$OUT/cases/$d.json" ] || try "$PYTHON" scripts/case_study.py --data $d --variate ${case#*:} --pred_len 96 "${BASE[@]}" "${CPU[@]}" --weights "${weights[@]}" --out "$OUT/cases/$d.json"
  done
}

extras() {
  [ -f "$OUT/synthetic.jsonl" ] || try "$PYTHON" examples/synthetic_lag.py --seeds 0 1 2 3 4 --device "$DEVICE" --out "$OUT/synthetic.jsonl" --track "$OUT/synthetic_delays.json"
  "$PYTHON" -c "import sys; from tmamba.data import find; find('NOAA', sys.argv[1])" "$DATA" 2> /dev/null || try "$PYTHON" -m tmamba.noaa --out "$DATA/noaa_pressure.npz"
  for change in "T-Mamba|" "no relations|leadlag=False;exchange=False" "no selected delays|delay=False" "exchange only|leadlag=False"; do
    tmamba --data NOAA --horizons 3 --seeds 0 1 2 --name "${change%%|*}" --set "${change#*|}" --out "$OUT/noaa.jsonl"
  done
  [ -f "$OUT/air_pressure.json" ] || try "$PYTHON" examples/air_pressure.py --data_dir "$DATA" --seeds 0 1 2 --device "$DEVICE" --out "$OUT/air_pressure.json"
  for task in ETTh1:96 ETTh1:336 ETTh2:96 ETTh2:336 ETTm1:96 ETTm2:96 Exchange:96 Exchange:336 Exchange:720; do for fold in 0 1 2; do for change in "T-Mamba|" "no mirror|mirror=0"; do
    start "$PYTHON" scripts/rolling.py --data ${task%:*} --pred_len ${task#*:} --fold $fold "${WHERE[@]}" "${CPU[@]}" --name "${change%%|*}" --set "${change#*|}" --out "$OUT/rolling.jsonl"
  done; done; done
  wait
}

tables() {
  show() { [ -n "$PRINT" ] || [ -f "$OUT/$2.jsonl" ] || return 0; echo -e "\n## $1\n"; try "$PYTHON" scripts/table.py "${@:3}"; }
  own=$OUT/benchmark.jsonl
  show "Benchmark, average of the horizons" benchmark "$own"
  show "Benchmark, every horizon" benchmark "$own" --full
  show "Baselines against T-Mamba" baselines "$own" "$OUT/baselines.jsonl" --variants
  show "Efficiency" efficiency "$OUT/efficiency.jsonl" --efficiency
  show "Growth with the number of variates" scaling "$OUT/scaling.jsonl" --efficiency
  show "Ablation at every horizon" ablation "$own" "$OUT/ablation.jsonl" --variants --data ETTh2 ETTm1 Weather Exchange
  show "Ablation at the shortest horizon" ablation "$own" "$OUT/ablation.jsonl" --variants --horizon 0 --data ETTh2 ETTm1 Weather Exchange Solar PEMS08
  show "Robustness" robustness "$OUT/robustness.jsonl" --robustness
  show "Missing, late and silent variates" missing "$OUT/missing.jsonl" --missing
  show "Sensitivity" sensitivity "$own" "$OUT/sensitivity.jsonl" --variants --horizon 0 --data ETTh1 ETTh2 ETTm1 Weather Exchange
  show "Rolling origins" rolling "$OUT/rolling.jsonl" --rolling
}

ALL="check benchmark baselines efficiency ablation robustness missing sensitivity cases extras tables"

main() {                                                                                           # a function: bash has read the whole file before the first run starts
  for part in "$@"; do [[ " $ALL " == *" $part "* ]] || { echo "unknown part $part, there are: $ALL"; exit 1; }; done
  try mkdir -p "$W" "$OUT/cases"
  for part in "$@"; do [ -n "$PRINT" ] && echo -e "\n# $part" || echo "== $part  $(date '+%F %T')"; $part; done
  [ -z "$PRINT" ] || return 0
  [ -s "$FAILED" ] || { echo "== everything done  $(date '+%F %T')"; return 0; }
  echo "== these commands failed, the same call of gpu.sh tries them again:"; cat "$FAILED"
  return 1
}
[ $# -gt 0 ] || set -- $ALL
main "$@"; exit
