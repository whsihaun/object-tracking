"""PCA9685 #1 on the Jetson (I2C bus 7, address 0x40): register-level servo driver on smbus2.

Library decision D3 = smbus2, student 2026-12-10 (installed in the project .venv, which is created with
--system-site-packages so the apt OpenCV (GStreamer) and Jetson.GPIO stay visible).

Channels (docs/design/03 section 2, owner table in hw/limits.py): ch0 laser pan, ch1 laser tilt, ch15
laser switch (MPS2222A base), ch12 / ch13 target mover. One driver object writes only its own channels.
This driver writes only
  - MODE1 (sleep / wake / auto-increment) and PRE_SCALE (while asleep, as the datasheet requires),
  - the four LEDn registers of the servo channels it was built with (default ch0, ch1).
Every other register is refused before anything goes on the bus: ch15 (the laser is switched only by
src/safety.py, through PCA9685LaserSwitch below, which writes nothing but the LED15 registers), the
ALL_LED registers 0xFA..0xFD (they would write all 16 channels, ch15 included), MODE2 and the
sub-addresses. Every channel write is read back;
a mismatch raises (stop at the first anomaly, AGENTS.md 5-1).

One chip, two processes (laser, target mover; hw/limits.py PCA_CHANNEL_OWNER). start() joins a chip that
is already awake at this prescale without touching MODE1 / PRE_SCALE, so the other process's servos keep
their pulse; it owns the chip (sleep, prescale, wake) only when no other channel is pulsing. close()
puts the chip to sleep only when no other channel is pulsing. start(adopt=True) keeps a pulse already on
its own channels (the target mover holds its pose between runs, docs/design/16 section 7).

Pulses are commanded in microseconds and clipped into the limits given (hw/limits.py). The pulse ->
angle map is not here: it is measured later and lives in the calibration module (AGENTS.md 5-5).
The microsecond -> count conversion assumes the nominal 25 MHz internal oscillator (not measured).

Starting point: third_party/aegis/src/aegis/hardware/pca9685.py (ServoKit based); rewritten for smbus2
so that every register write is in this file and testable on FakeBus below.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from hw import limits as L
from src.actuators import LaserOutput

BUS = 7                      # Jetson 40-pin header pins 3 / 5 (i2cdetect -y -r 7 shows 0x40 and 0x70)
ADDRESS = 0x40
PAN_CH, TILT_CH, LASER_CH = L.LASER_PAN_CH, L.LASER_TILT_CH, L.LASER_SWITCH_CH
SERVO_FREQ_HZ = 50
OSC_HZ = 25e6                # internal oscillator, nominal value (assumption: not measured)

MODE1, MODE2, PRE_SCALE = 0x00, 0x01, 0xFE
LED0_ON_L = 0x06
ALL_LED_REGS = range(0xFA, 0xFE)
MODE1_RESTART, MODE1_EXTCLK, MODE1_AI, MODE1_SLEEP, MODE1_ALLCALL = 0x80, 0x40, 0x20, 0x10, 0x01
MODE1_SUB_BITS = 0x0E        # SUB1..SUB3: answer on the sub-addresses 0x71 / 0x72 / 0x74
# MODE1 is always written as one of these two fixed values, never built from a read: on 2026-12-10
# 14:56 a read came back 0xFF and the old read-modify-write put 0x7F (SUB1..3, and EXTCLK, which sticks
# until a power cycle once accepted while asleep) into MODE1. ALLCALL (0x70) is the power-on default.
MODE1_ASLEEP = MODE1_SLEEP | MODE1_AI | MODE1_ALLCALL      # 0x31
MODE1_AWAKE = MODE1_AI | MODE1_ALLCALL                     # 0x21
FULL_BIT = 0x10              # bit 4 of LEDn_ON_H (full ON) and of LEDn_OFF_H (full OFF, wins over full ON)
FULL_OFF_REGS = [0x00, 0x00, 0x00, FULL_BIT]
OSC_WAKE_S = 0.001           # datasheet: oscillator needs 500 us after SLEEP is cleared


class PCA9685Error(RuntimeError):
    pass


def led_reg(ch: int) -> int:
    """First of the four LEDn registers (ON_L, ON_H, OFF_L, OFF_H) of channel ch."""
    return LED0_ON_L + 4 * ch


def prescale_for(freq_hz: float, osc_hz: float = OSC_HZ) -> int:
    """Datasheet 7.3.5: prescale = round(osc / (4096 * update rate)) - 1, valid 3..255."""
    p = round(osc_hz / (4096.0 * freq_hz)) - 1
    if not 3 <= p <= 255:
        raise ValueError(f"{freq_hz} Hz needs prescale {p}, outside 3..255")
    return p


def decode_channel(regs) -> dict:
    """The four LEDn register bytes -> on / off counts and the full ON / full OFF bits."""
    on_l, on_h, off_l, off_h = regs
    return {"on": on_l | ((on_h & 0x0F) << 8), "off": off_l | ((off_h & 0x0F) << 8),
            "full_on": bool(on_h & FULL_BIT), "full_off": bool(off_h & FULL_BIT)}


def on_jetson(model_path="/proc/device-tree/model") -> bool:
    """True only on a Jetson: PCA9685 #1 on bus 7 exists only there."""
    try:
        return "NVIDIA Jetson" in Path(model_path).read_text(errors="ignore")
    except OSError:
        return False


def open_bus(bus: int = BUS):
    from smbus2 import SMBus          # imported here: this module must load without the library
    return SMBus(bus)


class PCA9685Servos:
    """Servo pulses on a few channels of one PCA9685. Use start() before set_pulse_us(), close() always."""

    def __init__(self, bus, address: int = ADDRESS, channels=(PAN_CH, TILT_CH),
                 pulse_limits_us=L.LASER_SERVO_FIRST_RUN_US, freq_hz: float = SERVO_FREQ_HZ,
                 osc_hz: float = OSC_HZ) -> None:
        channels = tuple(channels)
        if LASER_CH in channels:
            raise ValueError(f"ch{LASER_CH} is the laser switch; it is never a servo channel")
        if not channels or any(not 0 <= ch <= 15 for ch in channels) or len(set(channels)) != len(channels):
            raise ValueError(f"bad servo channels {channels}")
        low, high = pulse_limits_us
        if not 0 < low <= high < 1e6 / freq_hz:
            raise ValueError(f"pulse limits {pulse_limits_us} us do not fit a {freq_hz} Hz period")
        self.bus, self.address, self.channels = bus, address, channels
        self.limits = (float(low), float(high))
        self.prescale = prescale_for(freq_hz, osc_hz)
        self.tick_us = (self.prescale + 1) / osc_hz * 1e6     # one of the 4096 counts of a period
        self.started = False
        self.last_us = {ch: None for ch in channels}
        self.commands = 0
        self.clipped = 0
        self.readback_mismatches = 0

    # --- guarded register access (every write goes through _check_writable) -----------------------
    def _writable(self, reg: int) -> bool:
        if reg in (MODE1, PRE_SCALE):
            return True
        return any(led_reg(ch) <= reg < led_reg(ch) + 4 for ch in self.channels)

    def _check_writable(self, reg: int, n: int = 1) -> None:
        bad = [r for r in range(reg, reg + n) if not self._writable(r)]
        if bad:
            raise PCA9685Error("refused write to register(s) " + ", ".join(f"0x{r:02X}" for r in bad)
                               + f" (writable: MODE1, PRE_SCALE, LEDn of ch {self.channels})")

    def _write(self, reg: int, value: int) -> None:
        self._check_writable(reg)
        self.bus.write_byte_data(self.address, reg, value & 0xFF)

    def _write_block(self, reg: int, values) -> None:
        self._check_writable(reg, len(values))
        self.bus.write_i2c_block_data(self.address, reg, list(values))

    def read(self, reg: int) -> int:
        return self.bus.read_byte_data(self.address, reg)

    def read_channel(self, ch: int) -> dict:
        """Read any channel (ch15 included: reading never changes an output). Byte reads, no AI needed."""
        return decode_channel([self.read(led_reg(ch) + i) for i in range(4)])

    def _write_channel(self, ch: int, regs) -> None:
        self._write_block(led_reg(ch), regs)
        back = [self.read(led_reg(ch) + i) for i in range(4)]
        if back != list(regs):
            self.readback_mismatches += 1
            raise PCA9685Error(f"ch{ch} read back {back} after writing {list(regs)}")

    # --- life cycle -------------------------------------------------------------------------------
    def start(self, adopt: bool = False) -> dict:
        """Get the chip ready for this driver's channels. No new pulse comes out.

        Chip already awake at this prescale -> join: MODE1 and PRE_SCALE are not written, so servos of
        another process keep their pulse. Each own channel goes to full OFF, or with adopt=True keeps a
        servo pulse already on it (inside this driver's limits): last_us then holds that pulse.
        Otherwise -> own the chip: refused if any other channel is not full OFF (sleeping would stop
        it, or waking would resume a stale pulse no process owns); then sleep, prescale, own channels
        full OFF, wake. Full OFF goes in before the wake, so a run that died while pulsing cannot resume.
        Returns the register values read before and after, the mode, the adopted pulses and the other
        channels found pulsing.
        """
        before = {"mode1": self.read(MODE1), "mode2": self.read(MODE2), "prescale": self.read(PRE_SCALE)}
        states = {ch: self.read_channel(ch) for ch in range(16)}
        others = [ch for ch in range(16) if ch not in self.channels and not states[ch]["full_off"]]
        awake = (before["mode1"] & ~MODE1_RESTART & 0xFF) == MODE1_AWAKE
        adopted = {}
        if awake and before["prescale"] == self.prescale:
            mode = "joined"
            for ch in self.channels:
                us = self._servo_pulse_us(states[ch])
                if adopt and us is not None:
                    self.last_us[ch] = us
                    adopted[ch] = us
                else:
                    self._write_channel(ch, FULL_OFF_REGS)
        else:
            if others:
                state = "awake at PRE_SCALE %d" % before["prescale"] if awake else "asleep"
                raise PCA9685Error(f"channel(s) {others} are not full OFF and the chip is {state} "
                                   f"(MODE1 0x{before['mode1']:02X}): taking the chip over would stop or "
                                   "resume them; nothing written")
            mode = "owner"
            self._write(MODE1, MODE1_ASLEEP)                    # fixed value: clears SUB1..3, never EXTCLK
            mode1 = self.read(MODE1)
            if (mode1 & ~MODE1_RESTART & 0xFF) != MODE1_ASLEEP:
                raise PCA9685Error(f"MODE1 read back 0x{mode1:02X} after writing 0x{MODE1_ASLEEP:02X}")
            self._write(PRE_SCALE, self.prescale)
            if self.read(PRE_SCALE) != self.prescale:
                raise PCA9685Error(f"PRE_SCALE read back {self.read(PRE_SCALE)} after writing {self.prescale}")
            for ch in self.channels:
                self._write_channel(ch, FULL_OFF_REGS)
            self._write(MODE1, MODE1_AWAKE)
            time.sleep(OSC_WAKE_S)
        mode1 = self.read(MODE1)
        if (mode1 & ~MODE1_RESTART & 0xFF) != MODE1_AWAKE:
            raise PCA9685Error(f"MODE1 read back 0x{mode1:02X}, expected 0x{MODE1_AWAKE:02X} (awake)")
        self.started = True
        return {"before": before, "after": {"mode1": mode1, "prescale": self.read(PRE_SCALE)}, "mode": mode,
                "adopted": adopted, "others_pulsing": others}

    def _servo_pulse_us(self, state: dict):
        """A plain servo pulse (ON = 0, OFF = counts, no full bits) inside this driver's limits -> us, else None."""
        if state["full_on"] or state["full_off"] or state["on"] != 0 or state["off"] == 0:
            return None
        us = state["off"] * self.tick_us
        return us if self.limits[0] - self.tick_us <= us <= self.limits[1] + self.tick_us else None

    def counts_for(self, us: float) -> int:
        return int(round(us / self.tick_us))

    def set_pulse_us(self, ch: int, us: float) -> dict:
        """Clip into the limits, write ON = 0 / OFF = counts (clears the full bits), read back."""
        if not self.started:
            raise PCA9685Error("start() first")
        if ch not in self.channels:
            raise PCA9685Error(f"ch{ch} is not a servo channel of this driver {self.channels}")
        if not math.isfinite(us):
            raise ValueError(f"ch{ch} pulse {us!r} us is not finite")
        applied, was_clipped = L.clamp(float(us), *self.limits, name=f"ch{ch} pulse")
        counts = self.counts_for(applied)
        self._write_channel(ch, [0x00, 0x00, counts & 0xFF, (counts >> 8) & 0x0F])
        self.commands += 1
        self.clipped += was_clipped
        self.last_us[ch] = applied
        return {"ch": ch, "cmd_us": float(us), "applied_us": applied, "clipped": was_clipped,
                "counts": counts, "readback_ok": True}

    def release(self, ch: int) -> None:
        """Full OFF on one servo channel: no pulse, the servo stops holding."""
        if ch not in self.channels:
            raise PCA9685Error(f"ch{ch} is not a servo channel of this driver {self.channels}")
        self._write_channel(ch, FULL_OFF_REGS)
        self.last_us[ch] = None

    def close(self) -> dict:
        """Full OFF on every own channel, then SLEEP unless another channel is still pulsing (another
        process owns it). Tries every step even if one fails; safe twice; works without start()."""
        result = {"released": [], "asleep": False, "others_pulsing": [], "errors": []}
        for ch in self.channels:
            try:
                self.release(ch)
                result["released"].append(ch)
            except Exception as e:                 # keep going: the other channel and SLEEP still matter
                result["errors"].append(f"release ch{ch}: {type(e).__name__}: {e}")
        try:
            result["others_pulsing"] = [ch for ch in range(16)
                                        if ch not in self.channels and not self.read_channel(ch)["full_off"]]
        except Exception as e:                     # the bus is failing: still try to sleep below
            result["errors"].append(f"read other channels: {type(e).__name__}: {e}")
        if not result["others_pulsing"]:
            try:
                self._write(MODE1, MODE1_ASLEEP)           # fixed value, not read-modify-write
                result["asleep"] = (self.read(MODE1) & ~MODE1_RESTART & 0xFF) == MODE1_ASLEEP
            except Exception as e:
                result["errors"].append(f"sleep: {type(e).__name__}: {e}")
        self.started = False
        return result


MODE2_INVRT, MODE2_OUTDRV = 0x10, 0x04


class PCA9685LaserSwitch(LaserOutput):
    """The laser switch on ch15 (MPS2222A base): full ON or full OFF, nothing else. A LaserOutput.

    Only src/safety.LaserGate calls set() (docs/design/08 section 3); tools build one and hand it to a
    LaserGate. It writes only the four LED15 registers, one byte at a time (no auto-increment needed),
    never MODE1 / MODE2 / PRE_SCALE / ALL_LED: the chip must already be awake (a servo driver started
    it). Order: OFF writes LED15_OFF_H full OFF first (full OFF wins over full ON, so the output is off
    after that one write); ON writes LED15_ON_H full ON first, then clears LED15_OFF_H. Every write is
    read back; a mismatch writes OFF and raises. set(True) is refused (OFF written, raises) when the
    chip is asleep, the output is inverted (MODE2 INVRT) or open-drain (MODE2 OUTDRV clear), since
    then full ON may not drive the base. The arm switch cuts the laser supply in hardware anyway.
    """

    def __init__(self, bus, address: int = ADDRESS) -> None:
        self.bus, self.address, self.ch = bus, address, LASER_CH
        self.base = led_reg(LASER_CH)
        self.on = False
        self.writes = 0
        self.readback_mismatches = 0

    def _write(self, reg: int, value: int) -> None:
        if not self.base <= reg < self.base + 4:
            raise PCA9685Error(f"laser switch refused write to register 0x{reg:02X} (only LED{LASER_CH})")
        self.bus.write_byte_data(self.address, reg, value & 0xFF)
        self.writes += 1

    def _read(self, reg: int) -> int:
        return self.bus.read_byte_data(self.address, reg)

    def state(self, block: bool = False) -> dict:
        """ch15 as the chip has it (read only). Default: four byte reads (no auto-increment needed).
        block=True: one auto-increment block read, only for a caller that has just read MODE1 with AI
        set (PCA9685Reader.snapshot): without AI every byte would repeat LED15_ON_L."""
        if block:
            regs = list(self.bus.read_i2c_block_data(self.address, self.base, 4))
            if len(regs) != 4:
                raise PCA9685Error(f"ch{LASER_CH} block read returned {len(regs)} bytes, expected 4")
            return decode_channel(regs)
        return decode_channel([self._read(self.base + i) for i in range(4)])

    def _off(self) -> None:
        self._write(self.base + 3, FULL_BIT)        # LED15_OFF_H: full OFF, wins over everything
        self._write(self.base + 1, 0x00)            # LED15_ON_H
        self.on = False

    def _check(self, want_on: bool) -> None:
        st = self.state()
        if st["full_off"] == want_on or st["full_on"] != want_on:
            self.readback_mismatches += 1
            raise PCA9685Error(f"ch{LASER_CH} read back {st} after switching {'ON' if want_on else 'OFF'}")

    def set(self, on: bool) -> None:
        if on is not True:
            self._off()
            try:
                self._check(False)
            except PCA9685Error:
                self._off()                         # one more try, then let the caller stop
                raise
            return
        mode1, mode2 = self._read(MODE1), self._read(MODE2)
        why = [w for w, bad in (("chip asleep (MODE1 SLEEP)", mode1 & MODE1_SLEEP),
                                ("output inverted (MODE2 INVRT)", mode2 & MODE2_INVRT),
                                ("open-drain output (MODE2 OUTDRV clear)", not mode2 & MODE2_OUTDRV)) if bad]
        if why:
            self._off()
            raise PCA9685Error(f"laser switch refused ON: {', '.join(why)} (MODE1 0x{mode1:02X}, MODE2 0x{mode2:02X})")
        self._write(self.base + 1, FULL_BIT)        # LED15_ON_H: full ON (still off: OFF_H full OFF wins)
        self._write(self.base + 3, 0x00)            # LED15_OFF_H: clear full OFF -> output ON
        self.on = True
        try:
            self._check(True)
        except PCA9685Error:
            self._off()
            raise

    def close(self) -> None:
        self._off()


SMBUS_BLOCK_MAX = 32        # smbus2 / Linux I2C_SMBUS_BLOCK_MAX: longest block read


def bus_runtime_pm(bus: int = BUS, devices: str = "/sys/bus/i2c/devices"):
    """The I2C controller's runtime power management setting (power/control of the controller that owns
    bus `bus`): "on" keeps the controller awake; "auto" lets it suspend after each transfer and wake for
    the next. On the Orin bus 7 with "auto", some single transfers took 3..5 ms longer while the camera
    ran (read-only probe runs, 2026-12-12). None if the file cannot be read."""
    try:
        return ((Path(devices) / f"i2c-{bus}").resolve().parent / "power" / "control").read_text().strip()
    except OSError:
        return None


class PCA9685Reader:
    """Read-only view of the chip for a process that only watches it (tools/laser_gate_run.py): the held
    servo pulses of ch0 / ch1 and whether the chip is awake at the servo prescale. It has no write path
    at all. awake() / held_pulse_us(): byte reads (no auto-increment needed). snapshot(): the same view
    in two transfers (auto-increment block read + PRE_SCALE), for the 100 Hz control tick: each transfer
    can be delayed, so fewer transfers per tick means fewer late ticks."""

    def __init__(self, bus, address: int = ADDRESS, freq_hz: float = SERVO_FREQ_HZ, osc_hz: float = OSC_HZ) -> None:
        self.bus, self.address = bus, address
        self.prescale = prescale_for(freq_hz, osc_hz)
        self.tick_us = (self.prescale + 1) / osc_hz * 1e6

    def read(self, reg: int) -> int:
        return self.bus.read_byte_data(self.address, reg)

    def awake(self) -> bool:
        """MODE1 SLEEP clear, PRE_SCALE at the servo rate, MODE2 not inverted: held pulses are on the pins."""
        return (not self.read(MODE1) & MODE1_SLEEP and self.read(PRE_SCALE) == self.prescale
                and not self.read(MODE2) & MODE2_INVRT)

    def _pulse_us(self, st: dict):
        if st["full_on"] or st["full_off"] or st["on"] != 0 or st["off"] == 0:
            return None
        return st["off"] * self.tick_us

    def held_pulse_us(self, ch: int):
        """The plain servo pulse ch holds (ON = 0, OFF = counts, no full bits) in us, else None."""
        return self._pulse_us(decode_channel([self.read(led_reg(ch) + i) for i in range(4)]))

    def snapshot(self, channels=(PAN_CH, TILT_CH)) -> dict:
        """awake() and held_pulse_us() of `channels` in two transfers: one auto-increment block read
        from MODE1 through the last LEDn register of the highest channel, then PRE_SCALE.

        MODE1 is the first byte, so it is right with or without auto-increment. Without MODE1 AI every
        other byte would repeat MODE1, so then nothing else is trusted: ai False, awake False, no
        pulses (the laser gate stays OFF). Both drivers here always write MODE1 with AI set
        (MODE1_ASLEEP / MODE1_AWAKE), so AI is clear only on a chip no driver has started.
        Returns {"ai", "awake", "pulses": {ch: us or None}, "mode1"}."""
        n = led_reg(max(channels)) + 4
        if n > SMBUS_BLOCK_MAX:
            raise ValueError(f"channels {tuple(channels)} need a {n}-byte block read (max {SMBUS_BLOCK_MAX})")
        regs = list(self.bus.read_i2c_block_data(self.address, MODE1, n))
        if len(regs) != n:
            raise PCA9685Error(f"block read returned {len(regs)} bytes, expected {n}")
        mode1 = regs[MODE1]
        none = {ch: None for ch in channels}
        if not mode1 & MODE1_AI:
            return {"ai": False, "awake": False, "pulses": none, "mode1": mode1}
        awake = bool(not mode1 & MODE1_SLEEP and not regs[MODE2] & MODE2_INVRT
                     and self.read(PRE_SCALE) == self.prescale)
        pulses = {ch: self._pulse_us(decode_channel(regs[led_reg(ch):led_reg(ch) + 4])) for ch in channels} \
            if awake else none
        return {"ai": True, "awake": awake, "pulses": pulses, "mode1": mode1}

class FakeBus:
    """In-memory PCA9685 register file for tests and --dry-run (same calls as smbus2.SMBus).

    Power-on values from the datasheet: MODE1 0x11, MODE2 0x04, PRE_SCALE 0x1E, every LEDn_OFF_H 0x10
    (full OFF). Modelled rules: PRE_SCALE is written only while SLEEP is set; a block write without
    MODE1 AI puts every byte into the first register, and a block read without AI returns the first
    register for every byte. Every write is recorded in `writes`; `transfers` counts bus transfers
    (one per byte read / write, one per block read / write).
    Fault switches for positive controls: drop_writes (registers whose writes are lost),
    corrupt_reads (registers whose reads come back changed) and ff_reads (registers that read 0xFF,
    as ch1 and MODE1 did on 2026-12-10 14:56). EXTCLK is modelled as sticky once written while asleep.
    """

    def __init__(self, address: int = ADDRESS) -> None:
        self.address = address
        self.regs = [0x00] * 256
        self.regs[MODE1], self.regs[MODE2], self.regs[PRE_SCALE] = 0x11, 0x04, 0x1E
        for ch in range(16):
            self.regs[led_reg(ch) + 3] = FULL_BIT
        self.writes: list[tuple[int, int]] = []
        self.drop_writes: set[int] = set()
        self.corrupt_reads: set[int] = set()
        self.ff_reads: set[int] = set()
        self.transfers = 0
        self.closed = False

    def _addr(self, addr: int) -> None:
        if addr != self.address:
            raise OSError(121, "Remote I/O error (no device at this address)")

    def _store(self, reg: int, value: int) -> None:
        self.writes.append((reg, value & 0xFF))
        if reg in self.drop_writes:
            return
        if reg == PRE_SCALE and not self.regs[MODE1] & MODE1_SLEEP:
            return
        if reg == MODE1:
            sticky = self.regs[MODE1] & MODE1_EXTCLK
            if value & MODE1_EXTCLK and not self.regs[MODE1] & MODE1_SLEEP:
                value &= ~MODE1_EXTCLK                     # only taken while already asleep
            value |= sticky
        self.regs[reg] = value & 0xFF

    def write_byte_data(self, addr: int, reg: int, value: int) -> None:
        self._addr(addr)
        self.transfers += 1
        self._store(reg, value)

    def write_i2c_block_data(self, addr: int, reg: int, data) -> None:
        self._addr(addr)
        self.transfers += 1
        ai = bool(self.regs[MODE1] & MODE1_AI)
        for i, value in enumerate(data):
            self._store(reg + i if ai else reg, value)

    def _load(self, reg: int) -> int:
        if reg in self.ff_reads:
            return 0xFF
        value = self.regs[reg]
        return value ^ 0x01 if reg in self.corrupt_reads else value

    def read_byte_data(self, addr: int, reg: int) -> int:
        self._addr(addr)
        self.transfers += 1
        return self._load(reg)

    def read_i2c_block_data(self, addr: int, reg: int, length: int) -> list:
        self._addr(addr)
        if not 1 <= length <= SMBUS_BLOCK_MAX:
            raise ValueError(f"block read length {length} outside 1..{SMBUS_BLOCK_MAX}")
        self.transfers += 1
        ai = bool(self.regs[MODE1] & MODE1_AI)
        return [self._load(reg + i if ai else reg) for i in range(length)]

    def close(self) -> None:
        self.closed = True
