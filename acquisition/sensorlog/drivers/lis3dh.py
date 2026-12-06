"""ST LIS3DH 3-axis accelerometer (Adafruit 2809), 12-bit high-resolution, FIFO in stream mode.

Sources: ST LIS3DH datasheet DocID 17530 Rev 1 (tables 3, 17, 22-26, 32-45, §5.1, §6.1) and ST
application note AN3308 DocID 18198 Rev 3 (§3.4 high-resolution mode, §4.2.1 data alignment,
§9.2-9.3.3 FIFO registers and stream mode, §9.5 "Retrieving data from FIFO").

Every sample is a distinct conversion because it is read out of the FIFO: the oldest entry sits in
OUT_X_L..OUT_Z_H (0x28..0x2D) and every read of those registers pops it. AN3308 §9.5 states that
the FIFO can be read "using every reading byte combination ... 1 multiple read of 196 bytes" and
that "the read address is automatically updated by the device; it rolls back to 0x28 when register
0x2D is reached". So a cycle reads FIFO_SRC_REG, then the n entries in bursts of 6 * CHUNK bytes
from 0x28 with the auto-increment bit (0xA8), yielding the bus between bursts. FIFO_SRC_REG (AN3308 §9.2.3, table 40): the
unread count is FSS[4:0], except that a full FIFO (32 unread) reads FSS = 31 with OVRN_FIFO = 1.

Data are 16-bit left-justified two's complement; in high-resolution mode (HR = 1, LPen = 0) the
upper 12 bits are valid, so value = int16 >> 4 digits (AN3308 §3.4, §4.2.1; worked example in
table 9: acceleration 350 mg reads 0xE0, 0x15 = 0x15E0 -> 5600 >> 4 = 350 digits of 1 mg).
Sensitivity in high-resolution mode, datasheet table 3: 1 / 2 / 4 / 12 mg/digit at +-2 / 4 / 8 /
16 g. `raw` in the rows is that signed 12-bit digit count. Timestamps follow the driver contract:
sample i of n gets `t_read - (n-1-i) * odr_period` with t_read the start of the cycle.

configure() also zeroes ACT_THS (0x3E), ACT_DUR (0x3F), INT1_CFG (0x30), INT2_CFG (0x34) and
CLICK_CFG (0x38): AN3308 §10 -- a non-zero ACT_THS left from an earlier user makes the chip drop to 10 Hz
low power when inactive, and BOOT only reloads the trimming, not these registers.

An empty FIFO is reported once as a `fifo_level` 0 row (a cycle that lands just before the first
sample is not a fault); two empty cycles in a row raise SensorError. period_s * odr_hz must be at
least 2, so a healthy cycle finds entries in the FIFO.

BDU is left 0: the output registers only change when the FIFO pops, which the burst does; no
source describes BDU together with the FIFO. The auxiliary-ADC temperature (TEMP_CFG_REG 0x1F,
OUT_ADC3 0x0C/0x0D) is not logged: it costs a third transaction per cycle and is only relative.
"""

from ..driver import Driver, Reading, SensorError, signed

WHO_AM_I = 0x0F
CHIP_ID = 0x33
TEMP_CFG_REG = 0x1F
CTRL_REG1 = 0x20
CTRL_REG2 = 0x21
CTRL_REG3 = 0x22
CTRL_REG4 = 0x23
CTRL_REG5 = 0x24
CTRL_REG6 = 0x25
REFERENCE = 0x26
OUT_X_L = 0x28
FIFO_CTRL_REG = 0x2E
FIFO_SRC_REG = 0x2F
INT1_CFG = 0x30
INT2_CFG = 0x34
CLICK_CFG = 0x38
ACT_THS = 0x3E
ACT_DUR = 0x3F

AUTO_INC = 0x80  # MSB of the sub-address (datasheet §6.1.1)
CTRL1_POWER_DOWN = 0x07  # ODR = 0000, LPen = 0, Zen = Yen = Xen = 1
CTRL1_XYZ = 0x07
CTRL4_HR = 0x08  # HR = 1; BDU = 0, BLE = 0, ST = 00, SIM = 0
CTRL5_BOOT = 0x80
CTRL5_FIFO_EN = 0x40
FIFO_BYPASS = 0x00
FIFO_STREAM = 0x80  # FM1:FM0 = 10, TR = 0, FTH = 0
FSS_MASK = 0x1F
OVRN_FIFO = 0x40
FIFO_DEPTH = 32
MIN_FILL = 2  # refuse period_s * odr_hz below this: a cycle must normally find entries
MAX_FILL = 24  # refuse period_s * odr_hz above this: leave headroom for scheduler lateness
CHUNK = 4  # FIFO entries per transaction: a burst holds the bus ~2.3 ms at 100 kHz instead of ~6 ms for 10

ODR = {1: 0x1, 10: 0x2, 25: 0x3, 50: 0x4, 100: 0x5, 200: 0x6, 400: 0x7}  # CTRL_REG1[7:4], table 26
RANGE = {2: (0, 1), 4: (1, 2), 8: (2, 4), 16: (3, 12)}  # g -> (FS1:FS0, mg/digit), table 3


class LIS3DH(Driver):
    MODEL = "LIS3DH"
    ADDRESSES = (0x18, 0x19)
    DEFAULTS = {"odr_hz": 100, "range_g": 2, "period_s": 0.1}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.odr_code = self.choice("odr_hz", ODR)
        self.fs_code, self.mg_per_digit = self.choice("range_g", RANGE)
        self.period_s = float(self.settings["period_s"])
        odr = self.settings["odr_hz"]
        if not MIN_FILL <= self.period_s * odr <= MAX_FILL:
            raise ValueError(f"LIS3DH: period_s={self.period_s} at {odr} Hz fills {self.period_s * odr:g} of the "
                             f"{FIFO_DEPTH}-entry FIFO per cycle; allowed: [{MIN_FILL}, {MAX_FILL}]")
        self.odr_period_ns = round(1e9 / odr)
        self.empty_cycles = 0

    def probe(self):
        try:
            return self.rd8(WHO_AM_I) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        self.empty_cycles = 0
        who = self.rd8(WHO_AM_I)
        if who != CHIP_ID:
            raise SensorError(f"LIS3DH at 0x{self.address:02X}: WHO_AM_I {who:#04x}, expected {CHIP_ID:#04x}")
        self.wr(CTRL_REG1, CTRL1_POWER_DOWN)
        self.wr(FIFO_CTRL_REG, FIFO_BYPASS)  # bypass clears the FIFO
        self.wr(CTRL_REG5, CTRL5_BOOT)
        self.clock.sleep(0.010)  # boot takes about 5 ms (AN3308 §4)
        self.wr(TEMP_CFG_REG, 0x00)  # auxiliary ADC and temperature sensor off
        self.wr(CTRL_REG2, 0x00)  # high-pass filter off, FDS = 0: raw data to registers and FIFO
        self.wr(CTRL_REG3, 0x00)
        self.wr(CTRL_REG4, (self.fs_code << 4) | CTRL4_HR)
        self.wr(CTRL_REG6, 0x00)
        for reg in (ACT_THS, ACT_DUR, INT1_CFG, INT2_CFG, CLICK_CFG):
            self.wr(reg, 0x00)  # AN3308 §10: no sleep-to-wake or interrupt logic left over from elsewhere
        self.wr(CTRL_REG5, CTRL5_FIFO_EN)
        self.rd8(REFERENCE)  # AN3308 §3.4: read REFERENCE to reset the filtering block
        self.wr(CTRL_REG1, (self.odr_code << 4) | CTRL1_XYZ)
        self.clock.sleep(8.0 / self.settings["odr_hz"])  # turn-on 7/ODR into 12-bit mode (AN3308 table 6)
        self.wr(FIFO_CTRL_REG, FIFO_STREAM)
        return {
            "odr_hz": self.settings["odr_hz"],
            "range_g": self.settings["range_g"],
            "mg_per_digit": self.mg_per_digit,
            "mode": "high-resolution 12-bit, FIFO stream",
            "period_s": self.period_s,
            "who_am_i": self.rd8(WHO_AM_I),
            "ctrl_reg1": self.rd8(CTRL_REG1),
            "ctrl_reg4": self.rd8(CTRL_REG4),
            "ctrl_reg5": self.rd8(CTRL_REG5),
            "fifo_ctrl_reg": self.rd8(FIFO_CTRL_REG),
        }

    def measure(self, t_ns):
        src = self.rd8(FIFO_SRC_REG)
        overrun = bool(src & OVRN_FIFO)
        n = FIFO_DEPTH if overrun else src & FSS_MASK
        if n == 0:
            self.empty_cycles += 1
            if self.empty_cycles >= 2:
                raise SensorError(f"LIS3DH at 0x{self.address:02X}: FIFO empty on two consecutive cycles, the chip is not sampling")
            return [Reading("fifo_level", 0, None, t_ns, "burst")]
        self.empty_cycles = 0
        data = b""
        for start in range(0, n, CHUNK):
            if start:
                yield 0.0  # let the bus's other chips in between: the MSA311 has no FIFO to absorb a delay
            data += self.rd(OUT_X_L | AUTO_INC, 6 * min(CHUNK, n - start))
        out = []
        for i in range(n):
            t = t_ns - (n - 1 - i) * self.odr_period_ns
            for axis, k in (("x", 0), ("y", 2), ("z", 4)):
                digits = signed(data[6 * i + k] | (data[6 * i + k + 1] << 8), 16) >> 4
                out.append(Reading(f"accel_{axis}_g", digits * self.mg_per_digit / 1000.0, digits, t))
        out.append(Reading("fifo_level", n, None, t_ns, "burst"))
        if overrun:
            out.append(Reading("fifo_overrun", 1, None, t_ns, "burst"))
        return out
