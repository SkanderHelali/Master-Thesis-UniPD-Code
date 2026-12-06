"""Broadcom APDS-9960 proximity + colour (RGBC) sensor; gesture engine off.

Datasheet: Broadcom APDS-9960 "Digital Proximity, Ambient Light, RGB and Gesture Sensor" (register map "Register Set", ENABLE/ATIME/WTIME/CONFIG/
PPULSE/CONTROL/ID/STATUS/RGBC field tables, Table 2 "Approximate Proximity Timing", Fig. 7 state
diagram, Fig. 8/9 proximity and colour flows). Accepted ID values come from the Adafruit CircuitPython
library (0xAB, 0xA8) and SparkFun's Arduino library (0xAB, 0x9C); the datasheet lists only 0xAB.

Data-ready, both confirmed in the datasheet (STATUS 0x93 field table and Fig. 8/9):
- PVALID (bit 1): "a proximity cycle has completed since PEN was asserted or since PDATA was last
  read. A read of PDATA automatically clears PVALID."
- AVALID (bit 0): "an ALS cycle has completed since AEN was asserted or since a read from any of the
  ALS/Colour data registers."

Cycle (host-triggered, so the IR emitter fires when the host says, which is what INTERLEAVE needs):
the chip's engines free-run once enabled, which would let the two units' emitters drift against
each other. So each cycle writes ENABLE = PON | PEN | AEN (flags reset on that assertion), waits for
the proximity burst plus the colour integration, polls STATUS until PVALID and AVALID, reads the
8 RGBC bytes in one block (they share one integration, and reading CDATAL latches all eight) and
PDATA (this clears both flags), then writes ENABLE = PON to stop the engines. It is assumed that
re-asserting PEN/AEN starts a fresh cycle on silicon exactly as Fig. 7 draws it; the bench check is
two consecutive cycles with a changed light level giving two different, non-stale results.

Proximity data is 8-bit (0-255; ADC full scale 255, datasheet Proximity Characteristics).
Colour data is 16-bit, full scale min(65535, 1025 x cycles), cycles = 256 - ATIME, 2.78 ms each.

Emitter-on window per cycle. The proximity burst takes t_prox = tINIT + tCNVT + (PPULSE+1) x tACC
(Table 2, e.g. 8 us pulses x 8 = 1.135 ms), with the LED on for (PPULSE+1) x tLED_ON of that. The
engines loop (prox, colour, prox, ...) so after the first burst the chip may start a second one
at the end of the colour integration, until the stop write lands. Worst case therefore
7 ms + 2 x t_prox + t_colour from the trigger. Defaults: 7 + 2 x 1.135 + 27.8 = 37.1 ms, inside half of
period_s = 0.1 s. `INTERLEAVE = True`: the constructor refuses a setting where that window does
not fit in half a period, so slot A's bursts are over before slot B's start and vice versa.

PDATA in steady state comes from the second proximity burst of the cycle (assumed): the engines
loop prox, colour, prox, and the host reads after the colour integration. All five rails carry
the trigger time (the ENABLE write), not the individual conversion times.

The first cycle after configure() also includes the datasheet's 7 ms EXIT SLEEP before the first
proximity burst (Fig. 7); the emitter-window guard in `__init__` adds it.

Interrupts: ENABLE PIEN = AIEN = 0, CONFIG2 saturation interrupts off, GCONF4 GIEN = 0; the
thresholds stay at power-on values (unused with the interrupts off); AICLEAR clears pending ones.
WAIT engine off (ENABLE WEN = 0; WTIME written 0xFF, the power-on value, explicitly).
"""

from ..driver import Driver, Reading, SensorError, wait_until

ENABLE = 0x80
ATIME = 0x81
WTIME = 0x83
PERS = 0x8C
CONFIG1 = 0x8D
PPULSE = 0x8E
CONTROL = 0x8F
CONFIG2 = 0x90
ID = 0x92
STATUS = 0x93
CDATAL = 0x94  # CDATAL..BDATAH = 0x94..0x9B: clear, red, green, blue, little-endian
PDATA = 0x9C
POFFSET_UR = 0x9D
POFFSET_DL = 0x9E
CONFIG3 = 0x9F
GCONF4 = 0xAB
AICLEAR = 0xE7  # special function: an address-only write clears all non-gesture interrupts

CHIP_IDS = (0xAB, 0xA8, 0x9C, 0x9E)  # 0x9E: reported on genuine parts; only an APDS9960 can sit at 0x39 here
CPSAT = 0x80  # STATUS: clear-channel ADC saturated
PGSAT = 0x40  # STATUS: proximity/gesture ADC saturated
PON = 0x01
AEN = 0x02
PEN = 0x04
PVALID = 0x02
AVALID = 0x01

CONFIG1_POR = 0x60  # reserved bits 6 and 5 must be written as 1 (datasheet CONFIG1 table)
CONFIG2_POR = 0x01  # reserved bit 0 must be written as 1; LED_BOOST = 100 %, no saturation interrupts

EXIT_SLEEP_S = 0.007  # SLEEP -> IDLE when the first engine is enabled (Fig. 7)
CYCLE_S = 0.00278  # one ATIME step
# PPLEN us -> (field, tINIT, tACC, tLED_ON) in ns, and the conversion time tCNVT, Table 2
PPLEN = {4: (0, 40800, 28600, 5400), 8: (1, 44900, 36730, 9500), 16: (2, 53000, 53100, 17700), 32: (3, 69400, 85700, 34000)}
TCNVT_NS = 796600
LDRIVE = {100: 0, 50: 1, 25: 2, 12.5: 3}  # mA, CONTROL 7:6
PGAIN = {1: 0, 2: 1, 4: 2, 8: 3}  # CONTROL 3:2
AGAIN = {1: 0, 4: 1, 16: 2, 64: 3}  # CONTROL 1:0
PULSES = {n: n - 1 for n in range(1, 65)}  # PPULSE 5:0 = count - 1
INTEGRATION_MS = {2.78: 1, 27.8: 10, 50.0: 18, 100.0: 36, 178.0: 64, 712.0: 256}  # ms -> ATIME steps


class APDS9960(Driver):
    MODEL = "APDS9960"
    ADDRESSES = (0x39,)
    INTERLEAVE = True
    # Prox: 50 mA, 4x gain, 8 pulses of 8 us (8-bit result, target at a few cm). Colour: 27.8 ms
    # (max 10241 counts), 4x gain. All four are starting values, to be tuned on the bench for the real target
    # and room light; none of them may saturate (clear == 10241, prox == 255).
    DEFAULTS = {"period_s": 0.1, "led_ma": 50, "prox_gain": 4, "pulse_us": 8, "pulses": 8, "als_gain": 4, "integration_ms": 27.8}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = float(self.settings["period_s"])
        if self.period_s <= 0:
            raise ValueError(f"{self.MODEL}: period_s must be > 0 (INTERLEAVE needs a period)")
        self.ldrive = self.choice("led_ma", LDRIVE)
        self.pgain = self.choice("prox_gain", PGAIN)
        self.pplen, t_init, t_acc, _ = self.choice("pulse_us", PPLEN)
        self.ppulse = self.choice("pulses", PULSES)
        self.again = self.choice("als_gain", AGAIN)
        self.cycles = self.choice("integration_ms", INTEGRATION_MS)
        self.t_prox_s = (t_init + TCNVT_NS + (self.ppulse + 1) * t_acc) / 1e9
        self.t_als_s = self.cycles * CYCLE_S
        self.emitter_window_s = EXIT_SLEEP_S + 2 * self.t_prox_s + self.t_als_s
        if self.emitter_window_s > self.period_s / 2:
            raise ValueError(
                f"{self.MODEL}: emitter window {self.emitter_window_s * 1e3:g} ms does not fit in half of "
                f"period_s={self.period_s:g} (emitters of the twin units must not overlap)"
            )
        self.wait_s = self.t_prox_s + self.t_als_s + 0.002
        self.regs = {
            ATIME: 256 - self.cycles,
            WTIME: 0xFF,
            PERS: 0x00,
            CONFIG1: CONFIG1_POR,
            PPULSE: (self.pplen << 6) | self.ppulse,
            CONTROL: (self.ldrive << 6) | (self.pgain << 2) | self.again,
            CONFIG2: CONFIG2_POR,
            POFFSET_UR: 0x00,
            POFFSET_DL: 0x00,
            CONFIG3: 0x00,
            GCONF4: 0x00,
        }

    def probe(self):
        try:
            return self.rd8(ID) in CHIP_IDS
        except OSError:
            return False

    def configure(self):
        self.wr(ENABLE, 0x00)  # everything off, interrupts off, gesture off (no soft reset exists)
        self.clock.sleep(0.025)  # a looping engine may take up to ~25 ms to stop (Adafruit library)
        for reg, value in self.regs.items():
            self.wr(reg, value)
        self.bus.write(self.address, bytes([AICLEAR]))
        self.wr(ENABLE, PON)
        self.clock.sleep(0.015)  # INITIALIZE 5.7 ms after PON; the 7 ms EXIT SLEEP happens at the first engine enable (Fig. 7)
        chip_id = self.rd8(ID)
        if chip_id not in CHIP_IDS:
            raise SensorError(f"APDS9960 at 0x{self.address:02X}: ID {chip_id:#04x}, expected one of {[hex(i) for i in CHIP_IDS]}")
        back = {reg: self.rd8(reg) for reg in self.regs}
        enable = self.rd8(ENABLE)
        bad = {f"{reg:#04x}": (back[reg], want) for reg, want in self.regs.items() if back[reg] != want}
        if enable != PON:
            bad["0x80"] = (enable, PON)
        if bad:
            raise SensorError(f"APDS9960 at 0x{self.address:02X}: registers read back wrong (got, wrote): {bad}")
        return {
            "mode": "host-triggered prox+rgbc",
            "period_s": self.period_s,
            "led_ma": self.settings["led_ma"],
            "prox_gain": self.settings["prox_gain"],
            "pulse_us": self.settings["pulse_us"],
            "pulses": self.settings["pulses"],
            "als_gain": self.settings["als_gain"],
            "integration_ms": self.settings["integration_ms"],
            "als_max_counts": min(65535, 1025 * self.cycles),
            "wait_ms": self.wait_s * 1e3,
            "emitter_window_ms": self.emitter_window_s * 1e3,
            "chip_id": f"0x{chip_id:02x}",
            "enable": f"0x{enable:02x}",
            **{f"reg_{reg:02x}": f"0x{value:02x}" for reg, value in back.items()},
        }

    def measure(self, t_ns):
        self.wr(ENABLE, PON | PEN | AEN)
        try:
            yield self.wait_s
            status = [0]

            def ready():
                status[0] = self.rd8(STATUS)
                return status[0] & (PVALID | AVALID) == (PVALID | AVALID)

            yield from wait_until(ready, 0.003, 0.030, "APDS9960 PVALID/AVALID")
            rgbc = self.rd(CDATAL, 8)  # reading CDATAL latches all eight bytes; clears AVALID
            prox = self.rd8(PDATA)  # clears PVALID
        except BaseException:
            # The engines keep firing the IR LED every ≈ 29 ms until told to stop: never leave
            # them running into the other emitters' windows because this cycle failed.
            try:
                self.wr(ENABLE, PON)
            except OSError:
                pass
            raise
        self.wr(ENABLE, PON)  # stop the engines until the next cycle
        c, r, g, b = (rgbc[i] | (rgbc[i + 1] << 8) for i in (0, 2, 4, 6))
        return [
            Reading("prox_counts", prox, prox, t_ns),
            Reading("clear_counts", c, c, t_ns),
            Reading("red_counts", r, r, t_ns),
            Reading("green_counts", g, g, t_ns),
            Reading("blue_counts", b, b, t_ns),
            # The chip's own saturation flags (CPSAT: clear channel, PGSAT: proximity): the
            # datasheet's two statements of the ALS maximum count disagree by 9 counts.
            Reading("saturation_flags", (status[0] & (CPSAT | PGSAT)) >> 6, status[0], t_ns),
        ]

    def shutdown(self):
        self.wr(ENABLE, 0x00)
