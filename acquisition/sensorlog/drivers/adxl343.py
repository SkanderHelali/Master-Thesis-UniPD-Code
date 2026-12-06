"""Analog Devices ADXL343 3-axis accelerometer (Adafruit 4097), full resolution, FIFO in stream mode.

Source: ADXL343 data sheet, Rev. 0 (Analog Devices; the copy Adafruit publishes for product 4097,
https://cdn-learn.adafruit.com/assets/assets/000/070/556/original/adxl343.pdf): register map
table 19 (p. 21), registers 0x2C-0x39 (pp. 23-25), FIFO section (pp. 18-19), "Serial
communications" (I2C data-rate limit, p. 13), "I2C" (addresses, p. 16), specifications (p. 3).
(The ADXL343 is register-compatible with the ADXL345; nothing here is taken from the ADXL345.)

Every sample is a distinct conversion because it is read out of the FIFO (stream mode, table 22:
"FIFO holds the last 32 data values"). Each read of DATAX0..DATAZ1 (0x32..0x37) pops one entry:
"FIFO reads must be done in burst or multiple-byte mode because each FIFO level is cleared after
any read (single- or multiple-byte) of FIFO", and there must be at least 5 us between the end of
a data read and the next data or FIFO_STATUS read (p. 19) -- one I2C transaction apart is far
longer. So one cycle is a FIFO_STATUS read followed by one 6-byte read per entry, handed back to
the scheduler after every CHUNK entries. FIFO_STATUS Entries (D5:D0) counts up to 33: 32 FIFO
slots plus the entry in the output filter; 32 or more means the FIFO was full and, in stream
mode, the oldest entry may already have been overwritten, which is reported as a `fifo_overrun`
burst row (the INT_SOURCE overrun bit is "set when FIFO is filled", so it would add nothing).

An empty FIFO is reported once as a `fifo_level` 0 row (a cycle that lands just before the first
sample is not a fault); two empty cycles in a row raise SensorError. period_s * odr_hz must be at
least 2, so a healthy cycle finds entries in the FIFO.

Full-resolution mode (DATA_FORMAT FULL_RES = 1, Justify = 0): 16-bit right-justified two's
complement, 256 LSB/g = 3.9 mg/LSB in every range (specifications p. 3), so value = raw / 256.
The ADXL343 has no temperature sensor and no soft reset; the configuration therefore starts by
putting the chip into standby with the FIFO bypassed, and enters measurement mode last.
Maximum I2C-limited ODR: "the minimum recommended communication speed for a 200 Hz output data
rate is 100 kHz" (p. 13), so 400 Hz and above are not offered.
"""

from ..driver import Driver, Reading, SensorError, signed

DEVID = 0x00
CHIP_ID = 0xE5
OFSX = 0x1E
OFSY = 0x1F
OFSZ = 0x20
BW_RATE = 0x2C
POWER_CTL = 0x2D
INT_ENABLE = 0x2E
INT_MAP = 0x2F
DATA_FORMAT = 0x31
DATAX0 = 0x32
FIFO_CTL = 0x38
FIFO_STATUS = 0x39

POWER_STANDBY = 0x00  # Link = AUTO_SLEEP = Measure = Sleep = 0
POWER_MEASURE = 0x08
FULL_RES = 0x08  # DATA_FORMAT D3; SELF_TEST = SPI = INT_INVERT = Justify = 0
FIFO_BYPASS = 0x00
FIFO_STREAM = 0x80 | 0x10  # FIFO_MODE = 10, Trigger = 0, Samples = 16 (only a watermark flag: no interrupt is enabled)
ENTRIES_MASK = 0x3F
FIFO_DEPTH = 32
MIN_FILL = 2  # refuse period_s * odr_hz below this: a cycle must normally find entries
MAX_FILL = 24  # refuse period_s * odr_hz above this: leave headroom for scheduler lateness
CHUNK = 4  # entries read between two yields
LSB_PER_G = 256

ODR = {12.5: 0x07, 25: 0x08, 50: 0x09, 100: 0x0A, 200: 0x0B}  # BW_RATE Rate bits, LOW_POWER = 0 (table 7)
RANGE = {2: 0, 4: 1, 8: 2, 16: 3}  # DATA_FORMAT Range bits (table 21)


class ADXL343(Driver):
    MODEL = "ADXL343"
    ADDRESSES = (0x53, 0x1D)  # ALT ADDRESS low / high; Adafruit 4097 ties it low by default
    DEFAULTS = {"odr_hz": 100, "range_g": 2, "period_s": 0.1}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rate_code = self.choice("odr_hz", ODR)
        self.range_code = self.choice("range_g", RANGE)
        self.period_s = float(self.settings["period_s"])
        odr = self.settings["odr_hz"]
        if not MIN_FILL <= self.period_s * odr <= MAX_FILL:
            raise ValueError(f"ADXL343: period_s={self.period_s} at {odr} Hz fills {self.period_s * odr:g} of the "
                             f"{FIFO_DEPTH}-entry FIFO per cycle; allowed: [{MIN_FILL}, {MAX_FILL}]")
        self.odr_period_ns = round(1e9 / odr)
        self.empty_cycles = 0

    def probe(self):
        try:
            return self.rd8(DEVID) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        self.empty_cycles = 0
        devid = self.rd8(DEVID)
        if devid != CHIP_ID:
            raise SensorError(f"ADXL343 at 0x{self.address:02X}: DEVID {devid:#04x}, expected {CHIP_ID:#04x}")
        self.wr(POWER_CTL, POWER_STANDBY)
        self.wr(FIFO_CTL, FIFO_BYPASS)  # clears the FIFO
        self.wr(INT_ENABLE, 0x00)
        self.wr(INT_MAP, 0x00)
        self.wr(OFSX, 0x00)
        self.wr(OFSY, 0x00)
        self.wr(OFSZ, 0x00)
        self.wr(DATA_FORMAT, FULL_RES | self.range_code)
        self.wr(BW_RATE, self.rate_code)
        self.wr(POWER_CTL, POWER_MEASURE)
        self.clock.sleep(2.0 / self.settings["odr_hz"] + 0.003)  # turn-on is 1/ODR + 1.1 ms (p. 4 note 7)
        self.wr(FIFO_CTL, FIFO_STREAM)
        return {
            "odr_hz": self.settings["odr_hz"],
            "range_g": self.settings["range_g"],
            "mode": "full resolution (256 LSB/g), FIFO stream",
            "period_s": self.period_s,
            "devid": self.rd8(DEVID),
            "bw_rate": self.rd8(BW_RATE),
            "power_ctl": self.rd8(POWER_CTL),
            "data_format": self.rd8(DATA_FORMAT),
            "fifo_ctl": self.rd8(FIFO_CTL),
        }

    def measure(self, t_ns):
        n = self.rd8(FIFO_STATUS) & ENTRIES_MASK
        if n > FIFO_DEPTH + 1:  # 32 entries plus the output filter's one; more is a corrupt read
            raise SensorError(f"ADXL343 at 0x{self.address:02X}: FIFO_STATUS reports {n} entries")
        if n == 0:
            self.empty_cycles += 1
            if self.empty_cycles >= 2:
                raise SensorError(f"ADXL343 at 0x{self.address:02X}: FIFO empty on two consecutive cycles, the chip is not sampling")
            return [Reading("fifo_level", 0, None, t_ns, "burst")]
        self.empty_cycles = 0
        out = []
        for i in range(n):
            if i and i % CHUNK == 0:
                yield 0.0
            data = self.rd(DATAX0, 6)
            t = t_ns - (n - 1 - i) * self.odr_period_ns
            for axis, k in (("x", 0), ("y", 2), ("z", 4)):
                raw = signed(data[k] | (data[k + 1] << 8), 16)
                out.append(Reading(f"accel_{axis}_g", raw / LSB_PER_G, raw, t))
        out.append(Reading("fifo_level", n, None, t_ns, "burst"))
        if n >= FIFO_DEPTH:
            out.append(Reading("fifo_overrun", 1, None, t_ns, "burst"))
        return out
