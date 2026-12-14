#!/usr/bin/env bash
# Tracking demo with the target mover: one run of the chosen predictor (new77, student decision 2026-12-14
# 19:41) as in the rs2 runs. tools/track_with_mover.py starts tools/track_run.py and, 10 s later, the
# mover's rand_sweep.
# The laser goes through the safety gate; the arm switch stays in the student's hand (AGENTS.md 3-1, 8).
#
#   ./demo.sh                       # one run: new77, seed 201
#   ./demo.sh kf_lag                # another condition, one run
#   ./demo.sh p kf_lag old new60 new77   # the whole rs2 loop, one run each
#   SEED=202 ./demo.sh              # another trajectory (rand_sweep seeds: train 1-16, val 101-103, test 201-203)
#   DRY=1 ./demo.sh                 # print the commands only, no prompt, nothing started
#
# Conditions: p = P centring (kp 12) | kf_lag = Kalman + latency 60 ms + spot feedback | old = learned
# predictor models/pred.npz + feedback | new60 / new77 = learned_new models/pred_rs_h512.npz (GRU step on
# the GPU) + feedback, latency 60 / 77 ms. Logs: logs/runs/<time>-<TAG>-<condition>-s<SEED>-{cam,ctrl}-orin.
# Before every run: laser arm OFF -> horn and rod check -> hands out of the work area -> arm ON -> Enter.
# Stop: Ctrl-C (laser OFF, the mover goes back to its start pose), then arm OFF; servo trouble: power OFF.
# At the end: tools/run_report.py on the runs (integrity, accuracy over the mover's play phase, vision,
# control, latency), then result: OK / FAILED.
set -u
cd "$(dirname "$0")" || exit 1
SEED=${SEED:-201}
TAG=${TAG:-demo}
DRY=${DRY:-}
PY=.venv/bin/python
CAM=(--beam on --seconds 150 --exposure-us 2000 --gain 8 --sensor-mode 4
     --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000)
NEW="--mode learned --feedback --model models/pred_rs_h512.npz --gru-backend trt"

opts() {                       # condition -> track_run options; unknown: status 2
  case $1 in
    p)      echo "--mode p --kp 12" ;;
    kf_lag) echo "--mode kf_lag --feedback --latency-ms 60" ;;
    old)    echo "--mode learned --feedback --model models/pred.npz --latency-ms 60" ;;
    new60)  echo "$NEW --latency-ms 60" ;;
    new77)  echo "$NEW --latency-ms 77" ;;
    *)      return 2 ;;
  esac
}

if [ $# -eq 0 ]; then CONDS=(new77); else CONDS=("$@"); fi
for c in "${CONDS[@]}"; do         # check every name before anything starts
  opts "$c" >/dev/null || { echo "unknown condition: $c (p kf_lag old new60 new77)"; exit 2; }
done

ok=0; failed=0; rids=()
for c in "${CONDS[@]}"; do
  if [ -z "$DRY" ]; then
    read -r -p "next: $c (seed $SEED). arm OFF -> horn/rod check -> hands out -> arm ON -> Enter = start, q = quit: " k
    [ "$k" = q ] && break
  fi
  rid="$(date +%Y-%m-%d-%H%M)-$TAG-$c-s$SEED"
  # shellcheck disable=SC2046  # opts is a word list on purpose
  cmd=("$PY" tools/track_with_mover.py --pattern rand_sweep --seed "$SEED" --mover-delay 10 --
       --run-id "$rid" $(opts "$c") "${CAM[@]}")
  rids+=("$rid")
  if [ -n "$DRY" ]; then echo "${cmd[*]}"; ok=$((ok + 1)); continue; fi
  echo "== $rid"
  if "${cmd[@]}"; then ok=$((ok + 1)); else failed=$((failed + 1)); echo "== $rid ended with an error"; fi
done
[ ${#rids[@]} -eq 0 ] && { echo "result: OK (no run started)"; exit 0; }
rep=("$PY" tools/run_report.py "${rids[@]}")
if [ -n "$DRY" ]; then echo "${rep[*]}"; echo "result: OK ($ok run(s), dry)"; exit 0; fi
echo; echo "== report"
"${rep[@]}"; rrc=$?
if [ "$failed" -eq 0 ] && [ "$rrc" -eq 0 ]; then echo "result: OK ($ok run(s))"
else echo "result: FAILED ($failed of $((ok + failed)) run(s) ended with an error; report exit $rrc)"; exit 1; fi
