"""Actuator limits — the only place these numbers live (AGENTS.md section 3-2).

Changing any value here needs an approved plan and a `rules:` or `hw:` commit
that says which value moved from what to what. Keep the mechanical stops
slightly outside these software limits so the software limit is hit first.

The generic SERVO_* / MOTOR_* values are still starter placeholders. The LASER_PAN_DEG /
LASER_TILT_DEG / LASER_WORK_AREA_MM limits come from the tape-measured rig (2026-12-12);
src/safety.py keeps the laser OFF while any of them is None. The MOVER_* values are rig
assumptions with their source next to each; re-check them once the rig is measured.
"""

# Servo / motor command limits (fill in from your rig, with the source of each number)
SERVO_MIN_DEG = -10.0   # e.g. measured linkage clearance minus margin
SERVO_MAX_DEG = 10.0
MOTOR_MAX_DUTY = 0.6    # fraction of full PWM duty for first runs; raise only after an approved plan

# Seconds a command may sit at a limit before the output returns to neutral (stall guard)
STALL_TIMEOUT_S = 2.0

# --- Laser pan / tilt and the laser safety gate (Jetson, src/safety.py) ----------------------------
# Values decided by the student 2026-12-12 (clock read 02:59 just after the approval), from the agent's
# proposal on the tape-measured rig: board 500 wide x 300 tall, laser pivot centred left-right and
# 200 mm above the board's bottom edge, 400 mm from the board (src/sensing/calib.py). Board frame:
# origin at the bottom edge centre, x right, y up [mm]. Angles are about the hw/laser_calib.json
# boresight (set by eye, design slope): the aim point is rough until the stage-3 grid, hence the margin.
# Two layers: anywhere in the angle box the beam lands on the board (corners x -178 / +195, y 38..255 by
# calib.laser_aim_mm); the work area is the board inset by 50 mm (about 7 deg at 400 mm), checked on
# the aim point. None would keep the laser OFF (reason "limits_unset").
LASER_PAN_DEG = (-24.0, 26.0)     # [deg]; -24.6 is the servo end (2500 us) left of the 00:42 boresight
# Mirrored from (-26, 24) when the pan direction in hw/laser_calib.json was corrected (more pulse = left):
# student's decision 2026-12-12 (clock read 18:27, "B가 실제와 같음" to "flip both directions and mirror
# the pan box?"). The tilt box keeps its values: with the corrected tilt direction its max is up again.
LASER_TILT_DEG = (-20.0, 7.0)     # [deg]; the low max keeps the beam below the board's top edge (y 300)
LASER_WORK_AREA_MM = ((-200.0, 50.0), (200.0, 50.0), (200.0, 250.0), (-200.0, 250.0))   # board inset 50 mm
# Safety gate thresholds: agent assumptions, not measured (plan approved by the student 2026-12-01).
SAFETY_CONFIRM_FRAMES = 5           # consecutive target detections before the laser may turn on
SAFETY_POS_STD_MAX_MM = 10.0        # target position std above this = tracking not stable (ball radius 20 mm)
SAFETY_OCCLUSION_TIMEOUT_S = 0.2    # no target detection for longer than this -> OFF (12 frames at 60 Hz)
SAFETY_WATCHDOG_S = 0.05            # control loop not updated for longer -> OFF and latch (5 ticks at 100 Hz)
# Laser pan / tilt servos, first drive (PCA9685 #1 ch0 pan / ch1 tilt, tools/servo_first_drive.py).
# Pulse widths, not angles: the pulse -> angle map is measured later (03 section 3) and lives in the
# calibration module. Agent assumptions, plan approved by the student 2026-12-10 (session from 14:34):
# MG90S 500..2500 us = 180 deg (03) gives ~11.1 us/deg, so the first band, 1400..1600 us, was about
# +/-9 deg, inside the design ranges (pan -19..+15, tilt -11..+14 deg), with the servos loose on the desk.
# Widened by the student's decision 2026-12-11 01:37 ("한계도 애초에 내가 정했는데 내가 풀겠다"): +/-9 deg
# showed nothing on the rig, so the band is now the whole MG90S pulse range assumed in 03 (MOVER_PULSE_US).
# The swing of a run is chosen with tools/servo_first_drive.py --swing-us. This band is for the drive
# tests only: the laser stays OFF there (ch15 refused), and laser runs still need LASER_PAN_DEG /
# LASER_TILT_DEG. Target mover channels on this PCA9685 are cut further by the tool (MOVER_* below).
LASER_SERVO_CENTER_US = 1500.0
LASER_SERVO_FIRST_RUN_US = (500.0, 2500.0)   # every command is clipped into this band (src/pca9685.py)
LASER_SERVO_FIRST_RUN_SPEED_US_S = 100.0     # glide speed between commands, ~9 deg/s
# tools/laser_align.py (the student asked for it 2026-12-11 20:24): jog the laser servos to the
# boresight pose by eye, laser module power OFF. Same jog values as the mover align (approved 18:29).
LASER_ALIGN_SPEED_DEG_S = 20.0               # jog speed in design servo degrees (11.1 us per deg)
LASER_ALIGN_MAX_AHEAD_DEG = 5.0              # the jog target never runs more than this ahead of the command
LASER_ALIGN_CHECK_DEG = 10.0                 # direction check: move this far from boresight, ask which way
LASER_ALIGN_IDENT_DEG = 5.0                  # which-servo check: wiggle +/- this much before each axis
# tools/laser_pattern.py: a fixed sine sweep of the laser servos around the boresight of
# hw/laser_calib.json, laser module power and arm OFF, for the beam-off run with the camera and the
# target mover (plan approved by the student 2026-12-12; clock read 01:02 just after the approval).
# Agent assumptions, not measured: the pan amplitude stays inside the 24.6 deg of travel left to the
# right of the 00:42 pan boresight; the durations are whole periods so the sweep ends on the
# boresight. Peak speeds (2 pi A / T: pan 10.5, tilt 12.6 deg/s) must stay at or below
# LASER_ALIGN_SPEED_DEG_S (checked by the tool).
LASER_PATTERN_PAN_AMP_DEG = 10.0             # design servo degrees either side of the boresight
LASER_PATTERN_TILT_AMP_DEG = 8.0
LASER_PATTERN_PAN_PERIOD_S = 6.0
LASER_PATTERN_TILT_PERIOD_S = 4.0
LASER_PATTERN_DURATION_S = 60.0
# Laser tracking (tools/track_run.py, tools/aim_calib.py, src/track/servo_cmd.py ramp; docs/design/17):
# no command of the tracking tools moves the laser servos faster or with more acceleration than this;
# --max-speed / --max-acc may only go lower (checked in src/track/config.py and servo_cmd.py).
# Speed: the plan with the recommended first-run value (= LASER_ALIGN_SPEED_DEG_S, approved 2026-12-11
# 18:29) was approved by the student 2026-12-12 (「진행해」; clock read 17:07 after it), AGENTS.md 3-3.
# Was 250 deg/s / 4000 deg/s^2 as unchecked tuning defaults in src/track/config.py before.
# Acceleration: agent assumption (full speed in 0.1 s), for the student to confirm.
# MG90S datasheet 0.1 s / 60 deg at 4.8 V (~600 deg/s, docs/design/03), not measured on the rig; 07
# section 6: once stage 2 measures the servo, start at 70-80 % of it. Widening is the student's call.
# Widened 20 -> 45 deg/s and 200 -> 800 deg/s^2: student's decision 2026-12-13 (「추천대로 45로 올려」,
# clock read 00:32). Basis (agent's recommendation): the angular speed the 14 mover recordings of
# 2026-12-12 ask of the laser (ball pixel -> calib.BallPlaneAim) has max 41.6 deg/s (sweep_a_x2; 20 deg/s
# was exceeded 19-25 % of the time in wide_x2 / full_10s / sweep_a_x2), and acceleration p95 690 deg/s^2
# in the fastest pattern (a second difference, noise included). Angle box and work area unchanged.
LASER_TRACK_MAX_SPEED_DEG_S = 45.0
LASER_TRACK_MAX_ACC_DEG_S2 = 800.0

# --- PCA9685 #1 channel owners (Jetson, I2C bus 7, 0x40) -----------------------------------------
# One chip, two processes (laser and target mover). Each process writes only the LEDn registers of
# its own channels. The chip-wide registers (MODE1 sleep / wake, PRE_SCALE) are written only by a
# process that finds no other channel pulsing (src/pca9685.py start / close). Source: the student's
# wiring and decisions 2026-12-10 16:10 (mover on the Jetson), 22:27 (PCA #2 dropped), 2026-12-11
# 03:26 (mover on ch12 / ch13). Which servo is on ch12 (lower) and ch13 (upper) is an assumption
# checked on the first mover drive (sweep_first: lower period 6 s, upper 4 s).
LASER_PAN_CH, LASER_TILT_CH, LASER_SWITCH_CH = 0, 1, 15
# arm switch sense: Jetson 40-pin header pin 31 (BOARD numbering, GPIO11), HIGH = armed (laser YwRobot
# 3.3 V rail through 440 ohm, ~70 kohm pull-down; docs/parts-list.md, circuit_breadboard.py W6).
ARM_SENSE_PIN = 31
ARM_STABLE_READS = 3                 # armed only after this many HIGH reads in a row; one LOW = disarmed
MOVER_LOWER_CH, MOVER_UPPER_CH = 12, 13
PCA_CHANNEL_OWNER = {LASER_PAN_CH: "laser", LASER_TILT_CH: "laser", LASER_SWITCH_CH: "laser",
                     MOVER_LOWER_CH: "mover", MOVER_UPPER_CH: "mover"}

# --- Target mover (Jetson PCA9685 #1 ch12 / ch13 since 2026-12-11, MG90S x 2) --------------------
# (Until 2026-12-10 it ran on a Raspberry Pi 3B + PCA9685 #2; the values below did not change.)
# Joint convention (docs/design/04_target_mover.md section 3, seen from the camera):
#   q1 = shoulder angle from horizontal; servo centre 90 deg = stick 1 vertical
#   q2 = elbow angle relative to stick 1; servo centre -90 deg (horn option B)
#   servo angle = q1 (shoulder), q2 + 180 (elbow); direction sign is checked on the first drive
# Source: FK grid search (1 deg) over the assumed rig of cad/rig_sketch_v4.py (L1 = L2 = 140 mm,
# shoulder axis 30 mm above the board bottom edge centre). Every (q1, q2) inside this box keeps the
# ball inside MOVER_BALL_AREA_MM and at least MOVER_BALL_MIN_R_MM from the shoulder, so each joint
# can be clamped on its own. Approved by the student 2026-11-25 01:28 (replaces the 04 proposal
# q1 20..160 / q2 -165..-15, whose corners put the ball off the board or into the shoulder block).
MOVER_Q1_DEG = (70.0, 155.0)              # servo 70..155; wooden wedges just outside (~65 / ~160)
MOVER_Q2_DEG = (-110.0, -20.0)            # servo 70..160; servo internal stops (0 / 180) are the hard stop
MOVER_Q1_FIRST_RUN_DEG = (80.0, 100.0)    # section 3-3: narrow range and low speed for the first drive
MOVER_Q2_FIRST_RUN_DEG = (-100.0, -80.0)
MOVER_MAX_SPEED_DEG_S = 120.0             # until system identification (09 stage 2), then 70-80 % of measured
MOVER_FIRST_RUN_MAX_SPEED_DEG_S = 30.0
MOVER_PULSE_US = (500.0, 2500.0)          # MG90S 0..180 deg assumed (03); second guard after the angle clamp
MOVER_PATTERN_MARGIN_DEG = 2.0            # a sweep's extremes stay this far inside the joint limits
# --align (target_mover.py): the student jogs one servo at a time to reference poses to measure the
# horn offset. The offset is unknown then, so the joint limits above cannot apply; only MOVER_PULSE_US
# and these two (approved by the student 2026-12-11 18:29 after the 18:18 run hit the floor).
MOVER_ALIGN_SPEED_DEG_S = 20.0            # jog speed in servo degrees
MOVER_ALIGN_MAX_AHEAD_DEG = 5.0           # the jog target never runs more than this ahead of the command
# scan (target_mover.py): a grid over a box wider than MOVER_Q*_DEG, recorded by the camera to find
# where the ball stays visible (the student's request 2026-12-11 19:15; box = the proposal the student
# started with, servo-reachable after mover/calib.json minus 5 deg). Needs mover/calib.json. Grid
# points whose ball (mover/kinematics.py, ASSUMED geometry) comes below MOVER_SCAN_MIN_BALL_Z_MM or
# closer than MOVER_BALL_MIN_R_MM to the shoulder are left out, and so is every tick on the way.
MOVER_SCAN_Q1_DEG = (30.0, 175.0)
MOVER_SCAN_Q2_DEG = (-145.0, 0.0)
MOVER_SCAN_STEP_DEG = 10.0
MOVER_SCAN_HOLD_S = 0.5                   # still frames at each grid point
MOVER_SCAN_MIN_BALL_Z_MM = 50.0           # ball centre above the board's bottom edge (radius 20 + 30 margin)
# Camera-visible box: the largest joint box whose every 10 deg scan point had the ball detected in
# >= 90 % of its settled frames (scan 2026-12-11 19:35 with camera 19:31; 70 of 224 points; map
# logs/runs/2026-12-11-1935-mover-scan-map.csv by tools/scan_map.py). Outside it the ball leaves the
# camera view (frame edges, checked on 12 saved frames). n = 1 exploratory run, and its camera log is
# VOID by check_log (4 gaps of 25-29 ms in 600 s, 0 frames dropped). Patterns must fit this box cut to
# MOVER_Q*_DEG; commands are still clamped to MOVER_Q*_DEG only. Chosen by the student 2026-12-11 19:50.
MOVER_VISIBLE_Q1_DEG = (80.0, 140.0)
MOVER_VISIBLE_Q2_DEG = (-105.0, -15.0)
# Ball position bounds used by the checks above (h, z in mm, origin = board bottom edge centre,
# h positive to the camera's right): work area 50 x 35 cm minus a 20 mm edge (rig_sketch_v4 al_*).
MOVER_BALL_AREA_MM = ((-230.0, 230.0), (70.0, 380.0))
MOVER_BALL_MIN_R_MM = 80.0                # keep the ball clear of the shoulder block (rig_sketch_v4 R_MIN)


def clamp(value, low, high, name="command"):
    """Clip a command into [low, high] and report whether it was clipped.

    Returns (clipped_value, was_clipped). Log was_clipped: a controller that
    keeps hitting its limits is saturating, and the log should show it.
    """
    if low > high:
        raise ValueError(f"{name}: low limit {low} is above high limit {high}")
    if value < low:
        return low, True
    if value > high:
        return high, True
    return value, False
