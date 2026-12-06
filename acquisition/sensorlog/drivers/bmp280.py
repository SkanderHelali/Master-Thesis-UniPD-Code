"""Bosch BMP280 barometer with the pressure dataset's settings.

Defaults follow `acquisition/arduino_quantizing/arduino_filters/generic_arduino_filters/bmp280_driver.cpp`, the UNO firmware that logged
the BMP280 pair: x4 temperature and x4 pressure oversampling, IIR filter off, one reading every
200 ms, Bosch's 32/64-bit integer compensation. Pressure is Q24.8 / 256 in double precision instead
of the UNO's float32.

`mode`:
- `"forced"` (default): the host starts one conversion per grid point and reads it when the
  `measuring` bit clears, so every row is a distinct conversion whatever the bus lateness. Same
  oversampling and no IIR, so per-sample statistics are those of the UNO regime; only the cadence
  moves from the chip's oscillator to the host's grid.
- `"normal"`: the UNO's free-running regime (125 ms standby, read every 200 ms). A read that
  follows the previous one by less than the chip's conversion period (≈ 146 ms worst case, and
  the standby timer's tolerance is unspecified) could return the same conversion twice, which
  nothing can tell afterwards; such a read is skipped and logged as a `late_skip` burst row. The
  guard is best effort: use this mode only where the pressure dataset's cadence must be reproduced.
"""

from ..driver import Driver, Reading, SensorError, signed, tdiv, u16_le, wait_until

CHIP_ID_REG = 0xD0
CHIP_ID = 0x58
RESET = 0xE0
RESET_CMD = 0xB6
STATUS = 0xF3
CTRL_MEAS = 0xF4
CONFIG = 0xF5
DATA = 0xF7  # press_msb..temp_xlsb, read as one burst so the shadow registers stay consistent
CALIB = 0x88

OSRS = {1: 1, 2: 2, 4: 3, 8: 4, 16: 5}
T_SB_MS = {0.5: 0, 62.5: 1, 125: 2, 250: 3, 500: 4, 1000: 5, 2000: 6, 4000: 7}
IIR = {0: 0, 2: 1, 4: 2, 8: 3, 16: 4}
SKIPPED = 0x80000  # the value of a data register whose measurement was skipped or never ran
MODE = {"forced": 0b01, "normal": 0b11}
MEASURING = 0x08  # STATUS bit 3
MEAS_POLL_S = 0.002
MEAS_TIMEOUT_S = 0.100


def t_measure_max_s(osrs_t, osrs_p):
    """Datasheet §3.8.1, the maximum: 1.25 ms + 2.3 ms per temperature sample + 2.3 ms per pressure sample + 0.575 ms."""
    return (1.25 + 2.3 * osrs_t + 2.3 * osrs_p + 0.575) / 1000.0

CALIB_NAMES = ("dig_T1", "dig_T2", "dig_T3", "dig_P1", "dig_P2", "dig_P3", "dig_P4", "dig_P5", "dig_P6", "dig_P7", "dig_P8", "dig_P9")
UNSIGNED = {"dig_T1", "dig_P1"}


def parse_calibration(buf):
    out = {}
    for i, name in enumerate(CALIB_NAMES):
        v = u16_le(buf, 2 * i)
        out[name] = v if name in UNSIGNED else signed(v, 16)
    return out


def compensate(adc_t, adc_p, c):
    """Bosch BMP280 integer compensation: (T in 0.01 °C, P in Pa as Q24.8 integer)."""
    var1 = (((adc_t >> 3) - (c["dig_T1"] << 1)) * c["dig_T2"]) >> 11
    var2 = (((((adc_t >> 4) - c["dig_T1"]) * ((adc_t >> 4) - c["dig_T1"])) >> 12) * c["dig_T3"]) >> 14
    t_fine = var1 + var2
    temp = (t_fine * 5 + 128) >> 8

    var1 = t_fine - 128000
    var2 = var1 * var1 * c["dig_P6"]
    var2 = var2 + ((var1 * c["dig_P5"]) << 17)
    var2 = var2 + (c["dig_P4"] << 35)
    var1 = ((var1 * var1 * c["dig_P3"]) >> 8) + ((var1 * c["dig_P2"]) << 12)
    var1 = (((1 << 47) + var1) * c["dig_P1"]) >> 33
    if var1 == 0:
        raise SensorError("BMP280: calibration gives a zero divisor")
    p = 1048576 - adc_p
    p = tdiv(((p << 31) - var2) * 3125, var1)
    var1 = (c["dig_P9"] * (p >> 13) * (p >> 13)) >> 25
    var2 = (c["dig_P8"] * p) >> 19
    p = ((p + var1 + var2) >> 8) + (c["dig_P7"] << 4)
    return temp, p


class BMP280(Driver):
    MODEL = "BMP280"
    ADDRESSES = (0x76, 0x77)
    DEFAULTS = {"rate_hz": 5.0, "osrs_t": 4, "osrs_p": 4, "standby_ms": 125, "iir": 0, "mode": "forced"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        self.mode_bits = self.choice("mode", MODE)
        self.ctrl_meas = (self.choice("osrs_t", OSRS) << 5) | (self.choice("osrs_p", OSRS) << 2) | self.mode_bits
        self.config = (self.choice("standby_ms", T_SB_MS) << 5) | (self.choice("iir", IIR) << 2)
        self.t_measure_s = t_measure_max_s(self.settings["osrs_t"], self.settings["osrs_p"])
        # normal mode: the worst-case time between two conversions, and so the shortest gap
        # between two reads that cannot return the same one twice
        self.conv_period_ns = int((self.t_measure_s + self.settings["standby_ms"] / 1000.0) * 1e9)
        self.last_read_ns = None
        self.calib_raw = None
        self.calib = None

    def probe(self):
        try:
            return self.rd8(CHIP_ID_REG) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        self.wr(RESET, RESET_CMD)
        self.clock.sleep(0.010)
        for _ in range(50):
            if not self.rd8(STATUS) & 0x01:  # im_update: NVM still being copied
                break
            self.clock.sleep(0.001)
        else:
            raise SensorError(f"BMP280 at 0x{self.address:02X}: NVM copy never finished")
        self.calib_raw = bytes(self.rd(CALIB, 24))
        self.calib = parse_calibration(self.calib_raw)
        self.wr(CONFIG, self.config)  # before ctrl_meas: config writes may be ignored in normal mode
        self.wr(CTRL_MEAS, self.ctrl_meas & ~0b11 if self.mode_bits == MODE["forced"] else self.ctrl_meas)  # forced: stay asleep until the first cycle
        self.clock.sleep(0.050)
        self.last_read_ns = None
        return {
            "mode": self.settings["mode"],
            "t_measure_max_ms": self.t_measure_s * 1e3,
            **{k: self.settings[k] for k in sorted(self.DEFAULTS)},
            "ctrl_meas": self.rd8(CTRL_MEAS),
            "config": self.rd8(CONFIG),
            "calibration": self.calib,
        }

    def identity(self):
        return "trim:" + self.calib_raw.hex()

    def calibration(self):
        return [(name, self.calib[name]) for name in CALIB_NAMES]

    def measure(self, t_ns):
        if self.mode_bits == MODE["forced"]:
            return self._measure_forced(t_ns)
        if self.last_read_ns is not None and t_ns - self.last_read_ns < self.conv_period_ns:
            return [Reading("late_skip", 1, None, t_ns, "burst")]  # would repeat the previous conversion
        self.last_read_ns = t_ns
        return self._read(t_ns)

    def _measure_forced(self, t_ns):
        self.wr(CTRL_MEAS, self.ctrl_meas)  # mode 01: one conversion, then back to sleep
        yield self.t_measure_s
        yield from wait_until(lambda: not self.rd8(STATUS) & MEASURING, MEAS_POLL_S, MEAS_TIMEOUT_S, "BMP280 conversion")
        return self._read(t_ns)

    def _read(self, t_ns):
        b = self.rd(DATA, 6)
        adc_p = (b[0] << 12) | (b[1] << 4) | (b[2] >> 4)
        adc_t = (b[3] << 12) | (b[4] << 4) | (b[5] >> 4)
        if adc_p == SKIPPED and adc_t == SKIPPED:  # one 0x80000 alone is a legitimate reading
            raise SensorError(f"BMP280 at 0x{self.address:02X}: no conversion in the data registers")
        temp, p = compensate(adc_t, adc_p, self.calib)
        return [
            Reading("temperature_C", temp / 100.0, adc_t, t_ns),
            Reading("pressure_Pa", p / 256.0, adc_p, t_ns),
        ]
