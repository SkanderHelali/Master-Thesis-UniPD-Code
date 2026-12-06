"""Vishay VCNL4040 proximity (+ ambient light) sensor, PS in active force mode.

Datasheet: Vishay VCNL4040, document 84274, Rev. 2.0 (20-Jan-2026): register map Table 1,
bit fields Tables 2-13, ID register 0x0C. Timing of the forced measurement: Vishay application
note "Designing the VCNL4040 Into an Application", document 84307, revision 06-Mar-2025, p. 7
and Fig. 18. Source of the register sequence: the two documents; the Adafruit CircuitPython
library was not used (it has no active-force support). Where the application note and the
datasheet disagree the datasheet wins: the note puts PS_HD in "PS_CONF3 of command code #3"; the
datasheet's Table 7 has it in PS_CONF2 = 0x03 high byte, bit 3.

Registers are 16-bit, little-endian on the wire (command code, low byte, high byte).

One cycle = one host-triggered conversion (PS_AF = 1, write PS_TRIG), so every sample is a
distinct conversion. The chip offers NO flag that says the forced conversion is done: INT_Flag
(0x0B high byte) reports only threshold events. The driver therefore waits a fixed time from
the end of the trigger write: the chip needs 0.5 T (trigger) + 3 T (DC-kill of ambient light)
+ 1 T (measurement) + 1 T (IRED shutdown) = 5.5 x PS_IT (app note p. 7, Fig. 18; the example
there is PS_IT = 8T -> 5.5 ms of chip time), and the driver yields 6 x PS_IT + 0.5 ms.
It is assumed that the 5.5 T figure holds on every unit; the bench check is that PS_Data differs
from a run with a longer wait by nothing but noise.

IRED emission window per cycle: <= 5.5 x PS_IT (the IRED is only on between trigger and shutdown;
8T = 1 ms pulses). With the defaults (4T = 0.5 ms) that is 2.75 ms. `INTERLEAVE = True`: slot B
is shifted by half the period, so the constructor refuses a setting whose wait (>= the window)
does not fit in half a period (default 3.5 ms in 50 ms; worst case, 8T, 6.5 ms in 25 ms at
period 0.05 s).

ALS: the ALS engine has no data-ready flag and no force mode (datasheet Table 1/2: only
ALS_SD, ALS_IT, ALS_PERS, ALS_INT_EN), it free-runs at its own 80 ms integration. It is shut
down by default (the light sensors cover ambient light). `als = True` enables it and logs
`als_counts` read at the PS cadence: at period_s < 0.08 s the same ALS conversion is read
twice, and at any period the reading is a free-running register, not a distinct conversion
(duplicate-prone, by design of the chip).

`multi_pulse` is restricted to 1: with PS_MPS > 1 the chip presumably emits n pulses per
conversion, so the measurement would take about n x PS_IT (assumed) and the fixed wait and the
emitter window above, both derived for a single pulse, would return the previous conversion or
understate the emission. Anything else raises ValueError until the bench has timed it.

Interrupts: ALS_INT_EN = 0, PS_INT = 00, PS_MS = 0, INT_Flag read once in configure() (clears it).
"""

from ..driver import Driver, Reading, SensorError, u16_le

ALS_CONF = 0x00
PS_CONF1 = 0x03  # low byte PS_CONF1, high byte PS_CONF2
PS_CONF3 = 0x04  # low byte PS_CONF3, high byte PS_MS
PS_CANC = 0x05
PS_DATA = 0x08
ALS_DATA = 0x09
INT_FLAG = 0x0B  # high byte INT_Flag
ID = 0x0C
CHIP_ID = 0x0186  # ID_L = 0x86, ID_M = 0x01 (Table 1 and Table 13)

ALS_SD = 0x01  # ALS_CONF low: ALS_IT = 00 (80 ms), ALS_PERS = 00, ALS_INT_EN = 0, bit 0 = ALS_SD
PS_SD = 0x01  # PS_CONF1 bit 0
PS_HD = 0x08  # PS_CONF2 bit 3: 1 = 16-bit output (PS_INT bits 1:0 stay 00 = no interrupt)
PS_AF = 0x08  # PS_CONF3 bit 3: active force mode
PS_TRIG = 0x04  # PS_CONF3 bit 2: one conversion per write of 1, self-clearing
WHITE_OFF = 0x80  # PS_MS bit 7: 1 = white channel disabled; PS_MS bit 6 = 0 normal operation

# PS_IT (3:1 of PS_CONF1) -> (field, T in units of 62.5 us); T = 125 us (app note p. 4)
PS_IT = {1: (0, 2), 1.5: (1, 3), 2: (2, 4), 2.5: (3, 5), 3: (4, 6), 3.5: (5, 7), 4: (6, 8), 8: (7, 16)}
DUTY = {40: 0, 80: 1, 160: 2, 320: 3}  # PS_Duty 7:6: 1/40 .. 1/320
LED_I = {50: 0, 75: 1, 100: 2, 120: 3, 140: 4, 160: 5, 180: 6, 200: 7}  # mA, PS_MS 2:0
MPS = {1: 0}  # PS_MPS 6:5 multi pulses: only 1 (2, 4, 8 = codes 1..3 would break the wait)
BITS = {12: 0, 16: PS_HD}
BOOL = {False: 0, True: 1}


class VCNL4040(Driver):
    MODEL = "VCNL4040"
    ADDRESSES = (0x60,)
    INTERLEAVE = True
    # 16-bit, PS_IT 4T = 0.5 ms pulses, 100 mA, 1 pulse, matte target at a few cm (an assumed
    # operating point): the IRED current x pulse length gives a reading well inside 16 bits.
    DEFAULTS = {"period_s": 0.1, "ps_it": 4, "led_ma": 100, "duty": 40, "ps_bits": 16, "multi_pulse": 1, "als": False}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = float(self.settings["period_s"])
        if self.period_s <= 0:
            raise ValueError(f"{self.MODEL}: period_s must be > 0 (INTERLEAVE needs a period)")
        self.it_field, units = self.choice("ps_it", PS_IT)
        self.led_code = self.choice("led_ma", LED_I)
        self.duty_code = self.choice("duty", DUTY)
        self.hd_bit = self.choice("ps_bits", BITS)
        self.mps_code = self.choice("multi_pulse", MPS)
        self.als = bool(self.choice("als", BOOL))
        it_us = units * 62.5
        self.emitter_window_s = 5.5 * it_us / 1e6  # trigger -> IRED shutdown, chip time
        self.wait_s = (6 * it_us + 500) / 1e6
        if self.wait_s > self.period_s / 2:
            raise ValueError(
                f"{self.MODEL}: conversion wait {self.wait_s * 1e3:g} ms does not fit in half of "
                f"period_s={self.period_s:g} (emitters of the twin units must not overlap)"
            )
        self.conf1 = (self.duty_code << 6) | (self.it_field << 1)
        self.conf2 = self.hd_bit
        self.conf3 = (self.mps_code << 5) | PS_AF
        self.ms = WHITE_OFF | self.led_code
        self.als_conf = 0 if self.als else ALS_SD

    def _wr_word(self, cmd, low, high):
        self.wr(cmd, bytes([low, high]))

    def _rd_word(self, cmd):
        return u16_le(self.rd(cmd, 2))

    def probe(self):
        try:
            return self._rd_word(ID) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        # Shut everything down first (no soft reset exists), then PS_CONF3/PS_MS (AF mode) while the
        # PS is off, and only then switch the PS on: PS_SD = 0 with AF = 0 would free-run.
        self._wr_word(ALS_CONF, ALS_SD, 0x00)
        self._wr_word(PS_CONF1, self.conf1 | PS_SD, self.conf2)
        self._wr_word(PS_CONF3, self.conf3, self.ms)
        self._wr_word(PS_CANC, 0x00, 0x00)
        self._wr_word(ALS_CONF, self.als_conf, 0x00)
        self._wr_word(PS_CONF1, self.conf1, self.conf2)
        self.rd(INT_FLAG, 2)  # reading INT_Flag clears it
        back = {
            "chip_id": self._rd_word(ID),
            "als_conf": self._rd_word(ALS_CONF),
            "ps_conf1_2": self._rd_word(PS_CONF1),
            "ps_conf3_ms": self._rd_word(PS_CONF3),
            "ps_canc": self._rd_word(PS_CANC),
        }
        if back["chip_id"] != CHIP_ID:
            raise SensorError(f"VCNL4040 at 0x{self.address:02X}: ID {back['chip_id']:#06x}, expected {CHIP_ID:#06x}")
        want = {
            "als_conf": self.als_conf,
            "ps_conf1_2": self.conf1 | (self.conf2 << 8),
            "ps_conf3_ms": self.conf3 | (self.ms << 8),
            "ps_canc": 0,
        }
        bad = {k: (back[k], v) for k, v in want.items() if back[k] != v}
        if bad:
            raise SensorError(f"VCNL4040 at 0x{self.address:02X}: registers read back wrong (got, wrote): {bad}")
        return {
            "mode": "ps-active-force",
            "period_s": self.period_s,
            "ps_it": self.settings["ps_it"],
            "led_ma": self.settings["led_ma"],
            "duty": self.settings["duty"],
            "ps_bits": self.settings["ps_bits"],
            "multi_pulse": self.settings["multi_pulse"],
            "als": self.als,
            "wait_ms": self.wait_s * 1e3,
            "emitter_window_ms": self.emitter_window_s * 1e3,
            **{k: f"0x{v:04x}" for k, v in back.items()},
        }

    def measure(self, t_ns):
        self._wr_word(PS_CONF3, self.conf3 | PS_TRIG, self.ms)
        yield self.wait_s
        ps = self._rd_word(PS_DATA)
        flags = self._rd_word(INT_FLAG)  # high byte: PS_SPFLAG (bit 6, "entering protection mode") among the threshold flags; clears on read
        out = [Reading("prox_counts", ps, ps, t_ns), Reading("int_flags", flags >> 8, flags, t_ns)]
        if self.als:
            als = self._rd_word(ALS_DATA)
            out.append(Reading("als_counts", als, als, t_ns))
        return out

    def shutdown(self):
        self._wr_word(ALS_CONF, ALS_SD, 0x00)
        self._wr_word(PS_CONF1, self.conf1 | PS_SD, self.conf2)
