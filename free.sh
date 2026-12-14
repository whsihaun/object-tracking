#!/usr/bin/env bash
# Free mode demo: the rod + ball are taken off the target mover and moved by hand; the laser follows the
# ball with the chosen predictor (learned_new = models/pred_rs_h512.npz, latency 77 ms, GRU step on the GPU,
# spot feedback; student decision 2026-12-14 19:41). No target mover runs. The run header says target = hand
# (tools/track_run.py --free): demo logs only, never a tracking comparison (AGENTS.md section 8).
#
#   ./free.sh check                   # beam OFF: the servos follow, the laser stays dark. First run: hide the
#                                     #   ball and move your hand in view; the servos must not follow the hand
#   ./free.sh                         # = ./free.sh new77, beam on
#   ./free.sh kf_lag                  # Kalman + latency 60 ms + feedback instead of the learned predictor
#   ./free.sh new77 --preview 8080    # extra tools/track_run.py options go through
#   DUR=120 ./free.sh                 # run length [s], default 300, at most 600 (track_run's hard limit)
#   DRY=1 ./free.sh                   # print the command only, no prompt, nothing started
#
# The safety gate is the same as in every run (src/safety.py, cannot be switched off): the laser is ON only
# with the arm switch ON, angles inside hw/limits.py, the aim inside the work area, the ball detected and the
# tracking stable, and the watchdog fine. End: Ctrl-C (laser OFF, servos OFF), then arm OFF.
# At the end: tools/run_report.py on the run (whole run as the window: there is no mover).
set -u
cd "$(dirname "$0")" || exit 1
MODE=${1:-new77}
[ $# -gt 0 ] && shift
DUR=${DUR:-300}
DRY=${DRY:-}
PY=.venv/bin/python
CAM=(--exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000)
NEW=(--mode learned --model models/pred_rs_h512.npz --gru-backend trt --latency-ms 77)

case $MODE in
  check)  o=("${NEW[@]}" --beam off) ;;
  new77)  o=("${NEW[@]}" --feedback --beam on) ;;
  kf_lag) o=(--mode kf_lag --feedback --latency-ms 60 --beam on) ;;
  *) echo "unknown mode: $MODE (check, new77, kf_lag)"; exit 2 ;;
esac
case $DUR in
  ''|*[!0-9]*) echo "DUR must be whole seconds, got '$DUR'"; exit 2 ;;
esac
if [ "$DUR" -lt 1 ] || [ "$DUR" -gt 600 ]; then echo "DUR must be 1-600 s, got $DUR"; exit 2; fi

rid="$(date +%Y-%m-%d-%H%M)-free-$MODE"
cmd=("$PY" tools/track_run.py --run-id "$rid" --free "${o[@]}" --seconds "$DUR" "${CAM[@]}" "$@")
rep=("$PY" tools/run_report.py "$rid")
if [ -n "$DRY" ]; then echo "${cmd[*]}"; echo "${rep[*]}"; exit 0; fi

cat <<EOF
Free mode '$MODE' for up to $DUR s (Ctrl-C ends it earlier). Before Enter:
  1. Laser arm switch OFF. Rod + ball off the mover horn.
  2. Hold the rod by its far end from the side: hand and head stay out of the space between the laser
     and the board (AGENTS.md 8: arm OFF before a hand goes into the work area).
  3. Keep the ball in front of the board, about where the mover held it (the aim assumes that plane).
     Never lift it toward anyone's face; the laser goes OFF when the aim leaves the work area or the
     ball is lost, but do not rely on that.
  4. Then arm ON (beam modes) and Enter. Stop: Ctrl-C, then arm OFF; servo trouble: power OFF.
EOF
read -r -p "Enter = start, q = quit: " k
[ "$k" = q ] && exit 0
echo "== $rid"
"${cmd[@]}"; rc=$?
echo; echo "== report"
"${rep[@]}"; rrc=$?
if [ "$rc" -eq 0 ] && [ "$rrc" -eq 0 ]; then echo "result: OK ($rid)"
else echo "result: FAILED ($rid: track_run exit $rc, report exit $rrc)"; exit 1; fi
