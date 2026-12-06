"""Vishay VEML7700 ambient light sensor (Adafruit 4162), one host-triggered integration per sample.

Sources: Vishay datasheet "VEML7700", Rev. 1.8, 28-Nov-2024, document 84286 (registers, tables 1-8,
slave address 0x10); Vishay application note "Designing the VEML7700 Into an Application", Rev.
06-Mar-2025, document 84323 (wake-up wait, resolution table, correction polynomial, PSM refresh times).

THE CHIP HAS NO DATA-READY FLAG (nor an interrupt pin: "Interrupt pin not available"). In continuous
mode the ALS/WHITE registers are simply overwritten when an integration ends, so a timed read can
return the same integration twice. Two ways to get distinct integrations:

(a) one-shot by ALS_SD, the choice made here: write ALS_SD = 0 (power on, which restarts the
    detection: "when the VEML7700 wakes up, the data will be refreshed by new detection"), wait for
    the datasheet's 2.5 ms start-up plus twice the integration time, write
    ALS_SD = 1, then read ALS and WHITE. In shutdown the registers hold the last result ("auto-
    memorization", datasheet p. 6), so the two reads cannot straddle the end of an integration, and
    the acquisition window is known to the host: it starts when the wake write is acknowledged.
(b) continuous with PSM_EN = 1: refresh times of 600 ms and up (app note table), but the host cannot
    tell when a refresh happened, so consecutive reads may repeat or skip. Rejected.

Cost of (a): about 207 ms of wait per sample at 100 ms (2.5 ms + 2 × IT + 5 ms), and the wake edge is host-timed. What the
datasheet does NOT say is whether the first integration after a wake-up is a complete, settled one;
the app note's own flow chart reads it after wake + integration time, which is what is done here.
The stale-data failure (reading before the integration ended) is silent, so the wait is generous: the
integration time with its +-30 % tolerance (x1.3) was judged too short by Adafruit's library, whose
readWait comments "Based on testing, it needs more. So doubling to be sure." (Adafruit_VEML7700.cpp), and
the wait here follows that empirical doubling. The bench check stays open (change the light between
samples and look for a lag). A full-scale ALS count (0xFFFF) is saturated: it is logged but no lux is
emitted. ALS_CONF (shut-down value) and PSM are read back and compared in configure().

Lux: counts x resolution, resolution = 0.0042 lx/count at gain x2 / 800 ms, doubling for each halving
of the integration time and for each step down the gain ladder x2, x1, x1/4, x1/8 (factors 1, 2, 8,
16: app note table "Resolution and maximum detection range"). For gain x1/4 and x1/8 the app note
applies the 4th-order correction polynomial; it is applied here and only there. Raw counts are logged
beside it, so any other lux model can be recomputed offline. NOTE: Adafruit's library uses 0.0036
lx/count at the reference setting; this driver follows the Vishay documents.
"""

from ..driver import Driver, Reading, SensorError, u16_le

ADDRESS = 0x10

REG_CONF = 0x00
REG_WH = 0x01
REG_WL = 0x02
REG_PSM = 0x03
REG_ALS = 0x04
REG_WHITE = 0x05
REG_INT = 0x06
REG_ID = 0x07
DEVICE_ID = 0x81  # low byte of the ID register; the high byte depends on the address option

CONF_SD = 0x0001  # ALS_SD: 1 = shut down
# bits 15:13 reserved 000, ALS_INT_EN (1) = 0, ALS_PERS (5:4) = 00 (1), reserved (10, 3:2) = 0

# gain -> (ALS_GAIN code, resolution factor relative to the x2 row)
GAIN = {2: (0b01, 1), 1: (0b00, 2), 0.25: (0b11, 8), 0.125: (0b10, 16)}
# integration time in ms -> ALS_IT code
INTEGRATION_MS = {25: 0b1100, 50: 0b1000, 100: 0b0000, 200: 0b0001, 400: 0b0010, 800: 0b0011}

WAKE_S = 0.0025  # app note, "Wake-up of the VEML7700": wait >= 2.5 ms after ALS_SD = 0
IT_FACTOR = 2.0  # integration time x2: Adafruit's empirical doubling (the datasheet tolerance alone is +-30 %)
MARGIN_S = 0.005
RES_BASE_E4 = 42  # 0.0042 lx/count at gain x2, IT 800 ms, in units of 1e-4 lx
POLY = (6.0135e-13, -9.3924e-9, 8.1488e-5, 1.0023)  # app note: a, b, c, d of the correction


def resolution_lx(gain, integration_ms):
    """Lux per count: exact integer arithmetic on the 0.0042 lx base, then one division."""
    factor = GAIN[gain][1]
    return RES_BASE_E4 * factor * (800 // integration_ms) / 10000


def correct(lux):
    a, b, c, d = POLY
    return (((a * lux + b) * lux + c) * lux + d) * lux


class VEML7700(Driver):
    MODEL = "VEML7700"
    ADDRESSES = (ADDRESS,)
    DEFAULTS = {"integration_ms": 100, "gain": 1, "rate_hz": 2.0}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        gain = self.choice("gain", GAIN)
        it = self.choice("integration_ms", INTEGRATION_MS)
        self._conf = (gain[0] << 11) | (it << 6)
        self._wait_s = WAKE_S + IT_FACTOR * self.settings["integration_ms"] / 1000 + MARGIN_S
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        if self.period_s < self._wait_s + 0.01:
            raise ValueError(f"{self.MODEL}: rate_hz={self.settings['rate_hz']} leaves no time for a {self._wait_s:.3f} s cycle")

    def _rd16(self, reg):
        return u16_le(self.rd(reg, 2))

    def _wr16(self, reg, value):
        self.wr(reg, bytes([value & 0xFF, value >> 8]))

    def probe(self):
        try:
            return self._rd16(REG_ID) & 0xFF == DEVICE_ID
        except OSError:
            return False

    def configure(self):
        # There is no reset command: write every register the driver relies on, shut down first.
        self._wr16(REG_CONF, self._conf | CONF_SD)
        self._wr16(REG_PSM, 0x0000)  # PSM_EN = 0: no power saving, integration time is the cycle
        self._wr16(REG_WH, 0xFFFF)  # thresholds are unused (INT disabled, no INT pin); park them open
        self._wr16(REG_WL, 0x0000)
        conf_rb, psm_rb = self._rd16(REG_CONF), self._rd16(REG_PSM)
        if (conf_rb, psm_rb) != (self._conf | CONF_SD, 0x0000):
            raise SensorError(f"{self.MODEL}: read-back ALS_CONF 0x{conf_rb:04X}, PSM 0x{psm_rb:04X} differ from "
                              f"0x{self._conf | CONF_SD:04X}, 0x0000")
        return {
            "mode": "one-shot via ALS_SD",
            "integration_ms": self.settings["integration_ms"],
            "gain": self.settings["gain"],
            "rate_hz": self.settings["rate_hz"],
            "wait_s": round(self._wait_s, 6),
            "resolution_lx_per_count": resolution_lx(self.settings["gain"], self.settings["integration_ms"]),
            "als_conf": conf_rb,
            "psm": psm_rb,
            "id": self._rd16(REG_ID),
        }

    def measure(self, t_ns):
        self._wr16(REG_CONF, self._conf)  # ALS_SD = 0: power on, detection restarts
        t_start = self.clock.monotonic_ns()
        yield self._wait_s
        self._wr16(REG_CONF, self._conf | CONF_SD)  # freeze the result before reading it
        als = self._rd16(REG_ALS)
        white = self._rd16(REG_WHITE)
        out = [Reading("als_counts", als, als, t_start), Reading("white_counts", white, white, t_start)]
        if als != 0xFFFF:  # full scale: saturated, counts only
            lux = als * resolution_lx(self.settings["gain"], self.settings["integration_ms"])
            if self.settings["gain"] in (0.25, 0.125):
                lux = correct(lux)
            out.append(Reading("lux", lux, None, t_start))
        return out

    def shutdown(self):
        self._wr16(REG_CONF, self._conf | CONF_SD)
