#!/usr/bin/env python3
"""Hardware-free tests for src/pca9685.py and tools/servo_first_drive.py (laser servo first drive).

Everything runs on src.pca9685.FakeBus; nothing touches I2C, a servo or the laser:

    .venv/bin/python tests/test_pca9685.py          (or: python3 -m pytest tests/test_pca9685.py)

Exit status 1 on any failure. Positive controls: a lost PRE_SCALE write, a corrupted read-back, a ch15
write and an ALL_LED write must each be caught; ch15 not full OFF must stop the tool before any write;
the write scanner must flag a ch15 write it is shown. The last test checks the preconditions
(driver commands > 0, fake bus writes > 0, tool runs > 0 with distinct counts > 2).
"""

import csv
import json
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from hw import limits as L                 # noqa: E402
from src import pca9685 as P               # noqa: E402
import servo_first_drive as T              # noqa: E402

SEEN = {"commands": 0, "bus_writes": 0, "tool_runs": 0, "tool_distinct": 0}
LASER_REGS = set(range(P.led_reg(P.LASER_CH), P.led_reg(P.LASER_CH) + 4))
FORBIDDEN = LASER_REGS | set(P.ALL_LED_REGS) | {P.MODE2}


def forbidden_writes(bus):
    """Writes that touched ch15, the ALL_LED registers or MODE2."""
    return [(r, v) for r, v in bus.writes if r in FORBIDDEN]


def raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def started(bus=None):
    bus = bus or P.FakeBus()
    drv = P.PCA9685Servos(bus)
    drv.start()
    return bus, drv


class NoSleep:
    """Skip real waits inside the tool (the glide pacing is tested on glide_points)."""
    def __enter__(self):
        self.saved = time.sleep
        time.sleep = lambda s: None

    def __exit__(self, *exc):
        time.sleep = self.saved
        return False


def run_tool(bus, wait=None, argv=None):
    out_dir = tempfile.mkdtemp(prefix="test-servo-")
    lines = []
    with NoSleep():
        code = T.run(["--dry-run", "--no-wait", "--out-dir", out_dir] + (argv or []), bus=bus,
                     wait=wait or (lambda msg: None), out=lines.append)
    csvs = list(Path(out_dir).glob("*-orin.csv"))
    rows = list(csv.DictReader(open(csvs[0]))) if csvs else []
    header = json.loads(next(Path(out_dir).glob("*-orin.json")).read_text()) if csvs else {}
    SEEN["bus_writes"] += len(bus.writes)
    return code, rows, header, lines


# --- conversion ---------------------------------------------------------------------------------------
def test_prescale_and_counts():
    assert P.prescale_for(50) == 121, P.prescale_for(50)          # 25e6 / (4096 * 50) = 122.07 -> 121
    drv = P.PCA9685Servos(P.FakeBus())
    assert abs(drv.tick_us - 4.88) < 1e-9, drv.tick_us
    assert [drv.counts_for(us) for us in (1400, 1500, 1600)] == [287, 307, 328]
    raises(ValueError, P.prescale_for, 2000)                       # prescale 2 < 3


def test_limits_are_the_approved_values():
    # widened from (1400, 1600) by the student's decision 2026-12-11 01:37
    assert L.LASER_SERVO_CENTER_US == 1500.0 and L.LASER_SERVO_FIRST_RUN_US == (500.0, 2500.0)
    assert L.LASER_SERVO_FIRST_RUN_SPEED_US_S == 100.0
    low, high = L.LASER_SERVO_FIRST_RUN_US
    assert low < L.LASER_SERVO_CENTER_US < high


# --- start / pulses / close ---------------------------------------------------------------------------
def test_start_sets_50hz_and_wakes_with_no_pulse():
    bus, drv = started()
    assert bus.regs[P.PRE_SCALE] == 121
    assert not bus.regs[P.MODE1] & P.MODE1_SLEEP and bus.regs[P.MODE1] & P.MODE1_AI, hex(bus.regs[P.MODE1])
    for ch in (P.PAN_CH, P.TILT_CH, P.LASER_CH):
        assert drv.read_channel(ch)["full_off"], ch
    assert forbidden_writes(bus) == [], forbidden_writes(bus)


def test_lost_prescale_write_is_caught():
    bus = P.FakeBus()
    bus.drop_writes = {P.PRE_SCALE}                                # positive control
    e = raises(P.PCA9685Error, P.PCA9685Servos(bus).start)
    assert "PRE_SCALE" in str(e), e


def test_start_after_a_dead_run_turns_the_old_pulse_off_before_waking():
    bus = P.FakeBus()
    bus.regs[P.MODE1] = 0x21                                       # awake, AI: a run died while pulsing
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = [0, 0, 0x33, 0x01]   # ch0 still at 307 counts
    P.PCA9685Servos(bus).start()
    w = bus.writes
    off_h_ch0 = max(i for i, (r, v) in enumerate(w) if r == P.led_reg(0) + 3 and v == P.FULL_BIT)
    wake = max(i for i, (r, v) in enumerate(w) if r == P.MODE1 and not v & P.MODE1_SLEEP)
    first_sleep = min(i for i, (r, v) in enumerate(w) if r == P.MODE1 and v & P.MODE1_SLEEP)
    assert first_sleep < off_h_ch0 < wake, (first_sleep, off_h_ch0, wake)


def test_pulse_is_written_and_read_back():
    bus, drv = started()
    r = drv.set_pulse_us(P.PAN_CH, 1500)
    SEEN["commands"] += 1
    assert r["counts"] == 307 and not r["clipped"] and r["readback_ok"], r
    assert bus.regs[P.led_reg(0):P.led_reg(0) + 4] == [0x00, 0x00, 0x33, 0x01]
    assert drv.read_channel(P.PAN_CH) == {"on": 0, "off": 307, "full_on": False, "full_off": False}
    assert drv.read_channel(P.TILT_CH)["full_off"]                 # the other channel untouched


def test_commands_outside_the_band_are_clipped():
    _, drv = started()
    hi = drv.set_pulse_us(P.PAN_CH, 2700)
    lo = drv.set_pulse_us(P.TILT_CH, 300)
    SEEN["commands"] += 2
    assert (hi["applied_us"], hi["counts"], hi["clipped"]) == (2500.0, 512, True), hi
    assert (lo["applied_us"], lo["counts"], lo["clipped"]) == (500.0, 102, True), lo
    assert drv.clipped == 2
    raises(ValueError, drv.set_pulse_us, P.PAN_CH, float("nan"))


def test_corrupted_read_back_stops_the_command():
    bus, drv = started()
    bus.corrupt_reads = {P.led_reg(P.PAN_CH) + 2}                  # positive control
    e = raises(P.PCA9685Error, drv.set_pulse_us, P.PAN_CH, 1500)
    assert "read back" in str(e) and drv.readback_mismatches == 1, (e, drv.readback_mismatches)


def test_block_write_without_auto_increment_is_caught():
    bus, drv = started()
    bus.drop_writes = {P.MODE1}
    bus.regs[P.MODE1] &= ~P.MODE1_AI                               # positive control: AI lost
    raises(P.PCA9685Error, drv.set_pulse_us, P.PAN_CH, 1500)


def test_laser_channel_and_all_led_are_refused():
    raises(ValueError, P.PCA9685Servos, P.FakeBus(), channels=(0, 15))
    bus, drv = started()
    n = len(bus.writes)
    raises(P.PCA9685Error, drv.set_pulse_us, P.LASER_CH, 1500)
    raises(P.PCA9685Error, drv.release, P.LASER_CH)
    raises(P.PCA9685Error, drv._write_block, P.led_reg(P.LASER_CH), [0, 0x10, 0, 0])
    raises(P.PCA9685Error, drv._write, 0xFA, 0)                    # ALL_LED_ON_L
    raises(P.PCA9685Error, drv._write_block, 0xFC, [0, 0])         # ALL_LED_OFF_L / _H
    raises(P.PCA9685Error, drv._write, P.MODE2, 0x00)
    raises(P.PCA9685Error, drv._write_block, P.led_reg(1), [0] * 5)  # runs past ch1 into ch2
    assert len(bus.writes) == n, bus.writes[n:]                    # refused before the bus


def test_forbidden_write_scanner_catches_a_ch15_write():
    bus = P.FakeBus()
    bus.write_byte_data(P.ADDRESS, P.led_reg(P.LASER_CH) + 1, P.FULL_BIT)   # positive control
    assert forbidden_writes(bus) == [(P.led_reg(P.LASER_CH) + 1, P.FULL_BIT)]


def test_close_releases_and_sleeps_twice_safely():
    bus, drv = started()
    drv.set_pulse_us(P.PAN_CH, 1550)
    drv.set_pulse_us(P.TILT_CH, 1450)
    SEEN["commands"] += 2
    r1, r2 = drv.close(), drv.close()
    for r in (r1, r2):
        assert r["released"] == [0, 1] and r["asleep"] and not r["errors"], r
    assert all(drv.read_channel(ch)["full_off"] for ch in (0, 1, 15))
    raises(P.PCA9685Error, drv.set_pulse_us, P.PAN_CH, 1500)       # start() again first


def test_close_keeps_going_when_one_step_fails():
    bus, drv = started()
    drv.set_pulse_us(P.TILT_CH, 1500)
    SEEN["commands"] += 1
    bus.corrupt_reads = {P.led_reg(P.PAN_CH) + 3}
    r = drv.close()
    assert r["released"] == [1] and r["asleep"] and len(r["errors"]) == 1, r


def test_wrong_address_is_an_os_error():
    raises(OSError, P.PCA9685Servos(P.FakeBus(address=0x41)).start)


def mode1_writes(bus):
    return [v for r, v in bus.writes if r == P.MODE1]


def test_ff_mode1_read_never_puts_sub_or_extclk_bits_in():
    # 2026-12-10 14:56: reads came back 0xFF during close(); the old read-modify-write wrote 0x7F
    bus, drv = started()
    drv.set_pulse_us(P.PAN_CH, 1500)
    SEEN["commands"] += 1
    bus.ff_reads = {P.MODE1}
    r = drv.close()
    assert not r["asleep"] and r["released"] == [0, 1], r          # the bad read is reported ...
    assert set(mode1_writes(bus)) <= {P.MODE1_ASLEEP, P.MODE1_AWAKE}, mode1_writes(bus)
    assert bus.regs[P.MODE1] == P.MODE1_ASLEEP, hex(bus.regs[P.MODE1])   # ... and the write was right
    bus2 = P.FakeBus()
    bus2.ff_reads = {P.MODE1}
    raises(P.PCA9685Error, P.PCA9685Servos(bus2).start)            # bad read in start(): stop
    assert set(mode1_writes(bus2)) <= {P.MODE1_ASLEEP}, mode1_writes(bus2)


def test_fake_bus_models_the_sticky_extclk_the_old_code_risked():
    bus = P.FakeBus()                                              # power-on: asleep
    bus.write_byte_data(P.ADDRESS, P.MODE1, (0xFF & 0x7F) | P.MODE1_SLEEP)   # positive control: old code
    bus.write_byte_data(P.ADDRESS, P.MODE1, P.MODE1_AWAKE)
    assert bus.regs[P.MODE1] & P.MODE1_EXTCLK, hex(bus.regs[P.MODE1])        # sticks: PWM would be dead
    awake = P.FakeBus()
    awake.regs[P.MODE1] = P.MODE1_AWAKE
    awake.write_byte_data(P.ADDRESS, P.MODE1, 0x7F)                # while awake it is not taken
    assert not awake.regs[P.MODE1] & P.MODE1_EXTCLK                # (matches the real chip: 0xBF, bit 6 = 0)


def test_start_from_the_state_the_old_close_left():
    bus = P.FakeBus()
    bus.regs[P.MODE1] = 0xBF                                       # read on the real chip at 14:57:59
    bus.regs[P.PRE_SCALE] = 121
    st = P.PCA9685Servos(bus, channels=(10,)).start()
    assert st["before"]["mode1"] == 0xBF and bus.regs[P.MODE1] == P.MODE1_AWAKE, (st, hex(bus.regs[P.MODE1]))
    assert not bus.regs[P.MODE1] & (P.MODE1_SUB_BITS | P.MODE1_EXTCLK)  # 0x71 / 0x72 / 0x74 gone


# --- one chip, two processes (laser ch0 / ch1, mover ch12 / ch13) ----------------------------------------
def laser_busy_bus(mode1=P.MODE1_AWAKE, prescale=121):
    """The chip as the laser process leaves it while running: awake, 50 Hz, ch0 pulsing at 307 counts."""
    bus = P.FakeBus()
    bus.regs[P.MODE1], bus.regs[P.PRE_SCALE] = mode1, prescale
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = [0, 0, 0x33, 0x01]
    return bus


def mover_driver(bus):
    return P.PCA9685Servos(bus, P.ADDRESS, (L.MOVER_LOWER_CH, L.MOVER_UPPER_CH), L.MOVER_PULSE_US)


def test_owner_table_is_the_one_the_driver_uses():
    assert (P.PAN_CH, P.TILT_CH, P.LASER_CH) == (0, 1, 15)
    assert L.PCA_CHANNEL_OWNER == {0: "laser", 1: "laser", 15: "laser", 12: "mover", 13: "mover"}


def test_mover_joins_a_chip_the_laser_is_using_and_leaves_it_awake():
    bus = laser_busy_bus()
    ch0_before = bus.regs[P.led_reg(0):P.led_reg(0) + 4]
    drv = mover_driver(bus)
    st = drv.start()
    assert st["mode"] == "joined" and st["others_pulsing"] == [0], st
    assert not [w for w in bus.writes if w[0] in (P.MODE1, P.PRE_SCALE)], bus.writes   # chip registers untouched
    drv.set_pulse_us(12, 1500)
    drv.set_pulse_us(13, 1600)
    SEEN["commands"] += 2
    r = drv.close()
    assert r["released"] == [12, 13] and not r["asleep"] and r["others_pulsing"] == [0] and not r["errors"], r
    assert bus.regs[P.led_reg(0):P.led_reg(0) + 4] == ch0_before and bus.regs[P.MODE1] == P.MODE1_AWAKE
    assert all(not P.led_reg(0) <= reg < P.led_reg(2) for reg, _ in bus.writes), "wrote a laser channel"
    # control: with no other channel pulsing, the same close puts the chip to sleep
    bus = laser_busy_bus()
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = P.FULL_OFF_REGS
    drv = mover_driver(bus)
    assert drv.start()["mode"] == "joined"
    r = drv.close()
    assert r["asleep"] and r["others_pulsing"] == [], r


def test_adopt_keeps_the_pose_a_mover_run_left_and_control_turns_it_off():
    for adopt in (True, False):
        bus = laser_busy_bus()
        counts = round(1600 / mover_driver(bus).tick_us)
        bus.regs[P.led_reg(12):P.led_reg(12) + 4] = [0, 0, counts & 0xFF, counts >> 8]
        drv = mover_driver(bus)
        st = drv.start(adopt=adopt)
        ch12 = drv.read_channel(12)
        if adopt:                                                  # pulse kept, no write to ch12
            assert list(st["adopted"]) == [12] and abs(drv.last_us[12] - 1600) < drv.tick_us, st
            assert ch12["off"] == counts and not ch12["full_off"], ch12
            assert not [w for w in bus.writes if P.led_reg(12) <= w[0] < P.led_reg(13)], bus.writes
        else:                                                      # control: full OFF as before
            assert st["adopted"] == {} and ch12["full_off"] and drv.last_us[12] is None, (st, ch12)
        assert drv.read_channel(13)["full_off"] and drv.last_us[13] is None


def test_owner_path_refuses_when_another_channel_pulses():
    for mode1, prescale in ((P.MODE1_ASLEEP, 121), (P.MODE1_AWAKE, 30)):   # asleep / awake at another rate
        bus = laser_busy_bus(mode1, prescale)
        e = raises(P.PCA9685Error, mover_driver(bus).start)
        assert "[0]" in str(e) and bus.writes == [], (e, bus.writes)
    bus = laser_busy_bus(P.MODE1_ASLEEP)                           # control: no other pulse -> owner path
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = P.FULL_OFF_REGS
    assert mover_driver(bus).start()["mode"] == "owner"


# --- glide ----------------------------------------------------------------------------------------------
def test_glide_points_respect_the_speed():
    for a, b in ((1500, 1600), (1600, 1400), (1400, 1500), (1500, 1503)):
        pts = T.glide_points(a, b, 100.0, 0.02)
        steps = [abs(y - x) for x, y in zip([a] + pts, pts)]
        assert pts[-1] == b and max(steps) <= 100.0 * 0.02 + 1e-9, (a, b, max(steps))
        assert len(pts) == max(1, round(abs(b - a) / 2.0)), (a, b, len(pts))
    assert T.glide_points(1500, 1500, 100.0) == [1500]
    raises(ValueError, T.glide_points, 1500, 1600, 0.0)


# --- the tool on the fake bus ---------------------------------------------------------------------------
def test_tool_dry_run_passes_and_logs_every_command():
    bus = P.FakeBus()
    code, rows, header, lines = run_tool(bus)
    assert code == 0, lines
    assert lines[-1] == "RESULT PASS", lines[-1]
    s = header["summary"]
    assert s["exit"] == "normal" and s["post_ok"] and s["clipped"] == 0 and s["readback_mismatches"] == 0, s
    assert header["rows_written"] == len(rows) == s["commands"] == 2 + 2 * 200, (len(rows), s["commands"])
    low, high = L.LASER_SERVO_CENTER_US - 100.0, L.LASER_SERVO_CENTER_US + 100.0   # default swing 100 us
    assert all(low <= float(r["applied_us"]) <= high and r["laser_on"] == "0" for r in rows)
    assert {r["step"] for r in rows} == {"1", "2", "3", "4"}
    for ch in ("0", "1"):
        us = [float(r["applied_us"]) for r in rows if r["ch"] == ch]
        assert (min(us), max(us), us[-1]) == (low, high, L.LASER_SERVO_CENTER_US), (ch, min(us), max(us))
    assert header["settings"]["swing_us"] == 100.0, header["settings"]  # default = the whole band
    assert forbidden_writes(bus) == [], forbidden_writes(bus)
    assert bus.regs[P.MODE1] == P.MODE1_ASLEEP and s["post_mode1"] == P.MODE1_ASLEEP and bus.closed
    SEEN["tool_runs"] += 1
    SEEN["tool_distinct"] = max(SEEN["tool_distinct"], s["distinct_counts"])


def test_tool_drives_only_the_chosen_channel_10():
    bus = P.FakeBus()
    code, rows, header, lines = run_tool(bus, argv=["--channels", "10"])
    s = header["summary"]
    assert code == 0 and lines[-1] == "RESULT PASS", lines[-6:]
    assert len(rows) == s["commands"] == 1 + 200 and {r["ch"] for r in rows} == {"10"}, (len(rows), s)
    assert {r["step"] for r in rows} == {"1", "2"} and header["settings"]["channels"] == [10]
    ch10 = set(range(P.led_reg(10), P.led_reg(10) + 4))
    assert {r for r, _ in bus.writes} <= ch10 | {P.MODE1, P.PRE_SCALE}, sorted({r for r, _ in bus.writes})
    assert all(P.decode_channel(bus.regs[P.led_reg(c):P.led_reg(c) + 4])["full_off"] for c in range(16))
    SEEN["tool_runs"] += 1


def test_tool_swing_30_keeps_four_channels_within_30_us_of_centre():
    bus = P.FakeBus()
    code, rows, header, lines = run_tool(bus, argv=["--channels", "0,1,4,5", "--swing-us", "30"])
    s, c = header["summary"], L.LASER_SERVO_CENTER_US
    assert code == 0 and lines[-1] == "RESULT PASS", lines[-6:]
    assert header["settings"]["swing_us"] == 30.0 and header["settings"]["channels"] == [0, 1, 4, 5]
    assert len(rows) == s["commands"] == 4 + 4 * 60 and s["clipped"] == 0, (len(rows), s)   # 15 + 30 + 15
    assert {r["step"] for r in rows} == {str(i) for i in range(1, 9)}
    for ch in ("0", "1", "4", "5"):
        us = [float(r["applied_us"]) for r in rows if r["ch"] == ch]
        assert (min(us), max(us), us[0], us[-1]) == (c - 30, c + 30, c, c), (ch, min(us), max(us))
    used = set().union(*(range(P.led_reg(ch), P.led_reg(ch) + 4) for ch in (0, 1, 4, 5)))
    assert {r for r, _ in bus.writes} <= used | {P.MODE1, P.PRE_SCALE}, sorted({r for r, _ in bus.writes})
    SEEN["tool_runs"] += 1


def test_tool_together_moves_four_channels_in_the_same_periods():
    bus = P.FakeBus()
    argv = ["--channels", "0,1,4,5", "--together", "--cycles", "3"]
    code, rows, header, lines = run_tool(bus, argv=argv)
    s, c = header["summary"], L.LASER_SERVO_CENTER_US
    low, high = c - 100.0, c + 100.0                               # default swing; mover band is wider
    assert code == 0 and lines[-1] == "RESULT PASS", lines[-6:]
    assert header["settings"]["together"] is True and header["settings"]["cycles"] == 3, header["settings"]
    glide = [r for r in rows if r["step"] == "5"]
    assert {r["step"] for r in rows} == {"1", "2", "3", "4", "5"}, sorted({r["step"] for r in rows})
    assert len(glide) == 4 * (50 + 5 * 100 + 50) and len(rows) == s["commands"] == 4 + len(glide), len(rows)
    for i in range(0, len(glide), 4):                              # one command per channel per 20 ms period
        group = glide[i:i + 4]
        assert [r["ch"] for r in group] == ["0", "1", "4", "5"], (i, group)
        assert len({r["cmd_us"] for r in group}) == 1, (i, group)
    for ch in ("0", "1", "4", "5"):
        us = [float(r["applied_us"]) for r in glide if r["ch"] == ch]
        assert (min(us), max(us), us[-1]) == (low, high, c), (ch, min(us), max(us), us[-1])
        assert us.count(high) == 3 and us.count(low) == 3, (ch, us.count(high), us.count(low))
    assert any("step 6  released [0, 1, 4, 5]" in ln for ln in lines), lines[-5:]
    assert forbidden_writes(bus) == [] and bus.regs[P.MODE1] == P.MODE1_ASLEEP
    SEEN["tool_runs"] += 1
    # control: without --together the same channels glide one per step
    code, rows, header, lines = run_tool(P.FakeBus(), argv=["--channels", "0,1,4,5", "--cycles", "3"])
    assert code == 0 and {r["step"] for r in rows} == {str(i) for i in range(1, 9)}, lines[-3:]
    for step, ch in zip("5678", ("0", "1", "4", "5")):
        assert {r["ch"] for r in rows if r["step"] == step} == {ch}, (step, ch)


def test_tool_together_failure_releases_every_channel():
    bus = P.FakeBus()
    def wait(msg):
        if msg.startswith("step 4 sent"):
            bus.corrupt_reads = {P.led_reg(4) + 2}                 # positive control: ch4 read-back fails in step 5
    code, rows, header, lines = run_tool(bus, wait, argv=["--channels", "0,1,4,5", "--together"])
    s = header["summary"]
    assert code == 1 and s["exit"].startswith("exception PCA9685Error"), s["exit"]
    assert {r["ch"] for r in rows if r["step"] == "5"} >= {"0", "1"}, rows[-4:]   # ch0 / ch1 were moving too
    # the fault stays on, so ch4's release read-back is reported as an error and the post-check fails,
    # while the registers themselves hold every channel full OFF and the chip asleep
    assert s["close"]["released"] == [0, 1, 5] and any("ch4" in e for e in s["close"]["errors"]), s["close"]
    assert not s["post_ok"] and lines[-1] == "RESULT FAIL" and bus.regs[P.MODE1] & P.MODE1_SLEEP
    assert all(P.decode_channel(bus.regs[P.led_reg(ch):P.led_reg(ch) + 4])["full_off"] for ch in (0, 1, 4, 5, 15))


def test_tool_keeps_mover_channels_inside_their_symmetric_band():
    lo, hi = T.mover_band_us(L.LASER_SERVO_CENTER_US)
    assert (round(lo, 1), round(hi, 1)) == (1277.8, 1722.2), (lo, hi)  # servo 70..110 deg (q1 70..155, q2 70..160)
    for extra in (["--together"], []):
        bus = P.FakeBus()
        code, rows, header, lines = run_tool(bus, argv=["--channels", "0,12,13", "--swing-us", "500"] + extra)
        s = header["summary"]
        assert code == 0 and lines[-1] == "RESULT PASS" and s["clipped"] == 0, (extra, lines[-4:])
        ch0 = [float(r["applied_us"]) for r in rows if r["ch"] == "0"]
        assert (min(ch0), max(ch0)) == (1000.0, 2000.0), (extra, min(ch0), max(ch0))   # control: full swing
        for ch in ("12", "13"):
            us = [float(r["applied_us"]) for r in rows if r["ch"] == ch]
            assert (min(us), max(us), us[-1]) == (lo, hi, 1500.0), (extra, ch, min(us), max(us))
        assert header["settings"]["mover_channels"] == [12, 13] and header["settings"]["targets_us"]["12"] == [hi, lo]
        assert any("ch12 (mover): glide kept to 1278..1722" in ln for ln in lines), lines[:12]
    SEEN["tool_runs"] += 1


def test_tool_refuses_bad_cycles_options_before_any_write():
    for opt in ("0", "21", "1.5", "-1", "abc", ""):
        bus = P.FakeBus()
        code, rows, header, lines = run_tool(bus, argv=["--cycles", opt])
        assert code == 2 and bus.writes == [] and rows == [], (opt, code, bus.writes)
        assert "--cycles" in lines[0], (opt, lines)


def test_tool_refuses_bad_swing_options_before_any_write():
    for opt in ("0", "4.9", "1000.1", "1001", "-30", "nan", "inf", "abc", ""):
        bus = P.FakeBus()
        code, rows, header, lines = run_tool(bus, argv=["--swing-us", opt])
        assert code == 2 and bus.writes == [] and rows == [], (opt, code, bus.writes)
        assert "--swing-us" in lines[0], (opt, lines)
    for opt in ("5", "1000"):                                      # both ends are accepted (laser channel)
        code, rows, header, lines = run_tool(P.FakeBus(), argv=["--channels", "0", "--swing-us", opt])
        us = [float(r["applied_us"]) for r in rows]
        assert code == 0 and max(us) - min(us) == 2 * float(opt), (opt, code, min(us), max(us))


def test_tool_gives_the_wide_swing_only_to_the_laser_channels():
    lo, hi = T.mover_band_us(L.LASER_SERVO_CENTER_US)
    assert T.WIDE_CHANNELS == (0, 1) and T.MOVER_CHANNELS == (12, 13), (T.WIDE_CHANNELS, T.MOVER_CHANNELS)
    code, rows, header, lines = run_tool(P.FakeBus(), argv=["--channels", "1,8,10", "--swing-us", "1000",
                                                            "--together"])
    assert code == 0 and header["summary"]["clipped"] == 0, lines[-4:]
    span = {ch: (min(float(r["applied_us"]) for r in rows if r["ch"] == ch),
                 max(float(r["applied_us"]) for r in rows if r["ch"] == ch)) for ch in ("1", "8", "10")}
    assert span["1"] == (500.0, 2500.0), span                      # control: the laser tilt gets the wide swing
    assert span["8"] == span["10"] == (lo, hi), span               # any other channel: the mover band only
    assert header["settings"]["wide_channels"] == [1], header["settings"]
    SEEN["tool_runs"] += 1


def test_tool_refuses_bad_channel_options_before_any_write():
    for opt in ("15", "0,15", "0,0", "16", "", "-1"):
        bus = P.FakeBus()
        code, rows, header, lines = run_tool(bus, argv=["--channels", opt])
        assert code == 2 and bus.writes == [] and rows == [], (opt, code, bus.writes)


def test_tool_stops_if_a_channel_not_chosen_is_pulsing():
    bus = P.FakeBus()
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = [0, 0, 0x33, 0x01]   # positive control: ch0 still pulsing
    code, rows, header, lines = run_tool(bus, argv=["--channels", "10"])
    assert code == 1 and bus.writes == [] and any("[0]" in ln for ln in lines), (code, lines)


def test_tool_stops_before_any_write_if_ch15_is_not_full_off():
    bus = P.FakeBus()
    bus.regs[P.led_reg(P.LASER_CH) + 3] = 0x00                     # positive control: ch15 not full OFF
    code, rows, header, lines = run_tool(bus)
    assert code == 1 and bus.writes == [] and rows == [], (code, bus.writes)
    assert any("ch15" in ln and "FAIL" in ln for ln in lines), lines


def test_tool_refuses_a_non_jetson_board():
    model = Path(tempfile.mkdtemp()) / "model"
    model.write_text("Raspberry Pi 3 Model B Rev 1.2\x00")
    lines = []
    assert T.run([], bus=P.FakeBus(), model_path=model, out=lines.append) == 1
    assert "not a Jetson" in lines[0], lines
    model.write_text("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\x00")
    assert T.on_jetson(model)
    assert T.run(["--no-wait"], bus=P.FakeBus(), model_path=model, out=lines.append) == 2


def test_tool_ctrl_c_releases_both_servos():
    def wait(msg):
        if msg.startswith("step 2 sent"):                          # ch0 and ch1 both pulsing now
            raise KeyboardInterrupt
    bus = P.FakeBus()
    code, rows, header, lines = run_tool(bus, wait)
    assert code == 1 and header["summary"]["exit"] == "Ctrl+C" and len(rows) == 2, (code, header["summary"])
    assert header["summary"]["post_ok"] and bus.regs[P.MODE1] & P.MODE1_SLEEP
    assert all(P.decode_channel(bus.regs[P.led_reg(ch):P.led_reg(ch) + 4])["full_off"] for ch in (0, 1, 15))


def test_tool_sigterm_and_sighup_release_both_servos():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        def wait(msg, sig=sig):
            if msg.startswith("step 1 sent"):
                signal.raise_signal(sig)
        bus = P.FakeBus()
        code, rows, header, lines = run_tool(bus, wait)
        assert code == 1 and header["summary"]["exit"] == f"signal (exit {128 + sig})", header["summary"]
        assert header["summary"]["post_ok"], header["summary"]
        assert signal.getsignal(sig) is not T._raise_exit          # handlers restored


def test_tool_read_back_failure_stops_mid_glide():
    bus = P.FakeBus()
    def wait(msg):
        if msg.startswith("step 2 sent"):
            bus.corrupt_reads = {P.led_reg(P.PAN_CH) + 2}          # positive control during step 3
    code, rows, header, lines = run_tool(bus, wait)
    s = header["summary"]
    assert code == 1 and s["exit"].startswith("exception PCA9685Error") and s["readback_mismatches"] >= 1, s
    assert lines[-1] == "RESULT FAIL" and bus.regs[P.MODE1] & P.MODE1_SLEEP


def awake_chip(pan_counts=456, tilt_counts=320):
    """A FakeBus the way a laser servo driver leaves it: awake (MODE1 0x21, AI set), servo prescale,
    ch0 / ch1 holding plain pulses, ch15 full OFF."""
    bus = P.FakeBus()
    reader = P.PCA9685Reader(bus)
    bus.regs[P.MODE1], bus.regs[P.MODE2], bus.regs[P.PRE_SCALE] = P.MODE1_AWAKE, 0x04, reader.prescale
    for ch, c in ((P.PAN_CH, pan_counts), (P.TILT_CH, tilt_counts)):
        bus.regs[P.led_reg(ch):P.led_reg(ch) + 4] = [0, 0, c & 0xFF, c >> 8]
    return bus, reader


def test_fake_bus_block_read_follows_auto_increment():
    # positive control of the fake itself: without AI the chip repeats the first register
    bus, _ = awake_chip()
    assert bus.read_i2c_block_data(P.ADDRESS, P.led_reg(0), 4) == [0, 0, 456 & 0xFF, 456 >> 8]
    bus.regs[P.MODE1] = P.MODE1_ALLCALL                   # AI clear
    assert bus.read_i2c_block_data(P.ADDRESS, P.led_reg(0) + 2, 4) == [456 & 0xFF] * 4
    raises(ValueError, bus.read_i2c_block_data, P.ADDRESS, 0, 33)
    raises(OSError, bus.read_i2c_block_data, 0x41, 0, 4)


def test_snapshot_matches_the_byte_reads_in_every_chip_state():
    cases = {
        "awake, two pulses": lambda b, r: None,
        "asleep": lambda b, r: b.regs.__setitem__(P.MODE1, P.MODE1_ASLEEP),
        "other prescale": lambda b, r: b.regs.__setitem__(P.PRE_SCALE, r.prescale + 1),
        "output inverted": lambda b, r: b.regs.__setitem__(P.MODE2, 0x04 | P.MODE2_INVRT),
        "pan full OFF": lambda b, r: b.regs.__setitem__(P.led_reg(0) + 3, P.FULL_BIT),
        "tilt full ON": lambda b, r: b.regs.__setitem__(P.led_reg(1) + 1, P.FULL_BIT),
        "pan ON count not 0": lambda b, r: b.regs.__setitem__(P.led_reg(0), 5),
        "tilt OFF count 0": lambda b, r: b.regs.__setitem__(P.led_reg(1) + 2, 0) or b.regs.__setitem__(P.led_reg(1) + 3, 0),
    }
    fields = 0
    for name, setup in cases.items():
        bus, reader = awake_chip()
        setup(bus, reader)
        snap = reader.snapshot((P.PAN_CH, P.TILT_CH))
        awake = reader.awake()
        want = {ch: (reader.held_pulse_us(ch) if awake else None) for ch in (P.PAN_CH, P.TILT_CH)}
        assert snap["ai"] and snap["awake"] == awake and snap["pulses"] == want, (name, snap, awake, want)
        fields += 3
    print(f"    {len(cases)} chip states, {fields} fields equal to the byte reads")


def test_snapshot_trusts_nothing_without_auto_increment():
    bus, reader = awake_chip()
    bus.regs[P.MODE1] = P.MODE1_ALLCALL                   # awake, but AI clear
    assert reader.awake() and reader.held_pulse_us(0) is not None      # byte reads still see the pulses
    snap = reader.snapshot()
    assert snap == {"ai": False, "awake": False, "pulses": {0: None, 1: None}, "mode1": P.MODE1_ALLCALL}, snap


def test_snapshot_needs_two_transfers_and_the_switch_block_state_one():
    bus, reader = awake_chip()
    n0 = bus.transfers
    reader.snapshot()
    assert bus.transfers - n0 == 2, bus.transfers - n0
    n0 = bus.transfers
    reader.awake(), reader.held_pulse_us(0), reader.held_pulse_us(1)
    assert bus.transfers - n0 == 11, bus.transfers - n0                 # the old way
    sw = P.PCA9685LaserSwitch(bus)
    for regs in ([0, 0, 0, P.FULL_BIT], [0, P.FULL_BIT, 0, 0], [0, P.FULL_BIT, 0, P.FULL_BIT], [0, 0, 7, 1]):
        bus.regs[P.led_reg(15):P.led_reg(15) + 4] = regs
        n0 = bus.transfers
        blk = sw.state(block=True)
        assert bus.transfers - n0 == 1 and blk == sw.state(), (regs, blk)
    raises(ValueError, reader.snapshot, (0, 7))                      # 0x00..LED7 = 38 bytes > 32


def test_bus_runtime_pm_reads_the_controller_setting():
    root = Path(tempfile.mkdtemp())
    ctrl = root / "platform" / "c250000.i2c"
    (ctrl / "i2c-7").mkdir(parents=True)
    (ctrl / "power").mkdir()
    (ctrl / "power" / "control").write_text("auto\n")
    (root / "devices").mkdir()
    (root / "devices" / "i2c-7").symlink_to(ctrl / "i2c-7")
    assert P.bus_runtime_pm(7, devices=str(root / "devices")) == "auto"
    (ctrl / "power" / "control").write_text("on\n")
    assert P.bus_runtime_pm(7, devices=str(root / "devices")) == "on"
    assert P.bus_runtime_pm(8, devices=str(root / "devices")) is None


def test_zz_preconditions():
    # AGENTS.md 5-4: a PASS means something only if the code under test really ran
    assert SEEN["commands"] > 0 and SEEN["bus_writes"] > 0 and SEEN["tool_runs"] > 0, SEEN
    assert SEEN["tool_distinct"] > 2, SEEN
    print(f"    driver commands {SEEN['commands']}, tool fake-bus writes {SEEN['bus_writes']}, "
          f"full tool runs {SEEN['tool_runs']} (distinct (ch, counts) {SEEN['tool_distinct']})")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                            # report every test, then exit 1
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed or not tests else 0)
