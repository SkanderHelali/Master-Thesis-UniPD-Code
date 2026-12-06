"""Lite-On LTR-390UV-01 in ALS mode (Adafruit 4831), paced by the MAIN_STATUS data-status bit.

Sources: Lite-On "LTR-390UV-01" datasheet, Rev. 1.1 (6-Apr-15), BNS-OD-FC002/A4: I2C address 0x53 (sec.
V), register map (sec. 6), MAIN_CTRL 6.1, ALS_UVS_MEAS_RATE 6.2, ALS_UVS_GAIN 6.3, PART_ID 6.4 (0xB2),
MAIN_STATUS 6.5, ALS_DATA 6.6, INT_CFG 6.10, wake-up time 5 ms typ. / 10 ms max (sec. 4.3), block read
(sec. 5.IV), pseudo code (sec. 8). The datasheet has no lux equation; the one used is the one Lite-On
and Adafruit_CircuitPython_LTR390 give (Adafruit's `lux`):

    lux = 0.6 x ALS_DATA / (gain x Int) x Wfac,   Int = conversion time / 100 ms,   Wfac = 1 (no window)

Distinct samples. MAIN_STATUS bit 3 is "UVS/ALS data status": 1 = new data, "Data has not been read and
will be cleared after read". The status and the ALS data are read in ONE block read from MAIN_STATUS
(0x07) through ALS_DATA_2 (0x0F): the datasheet locks every register in 0x07-0x18 for the duration of a
read that points into that range, "to ensure the data in the registers is from the same measurement",
so the status bit that is tested and the data that are used cannot belong to different conversions, and
whichever read clears the flag, it is cleared by the read that took the data. It is assumed that the chip
auto-increments across a block read (the datasheet draws one); to be confirmed on the bench by comparing
the block with single-register reads.

Pacing (`period_s` = 0). After a sample the driver yields 0.9 x one period, then polls the block every
5 % of a period, so the loop locks onto the chip's conversion phase and costs about two transactions per
sample (one if the phase is already right); no new data within 3 periods is a SensorError. The effective
period is max(measurement rate, conversion time), as the datasheet says a rate faster than the ADC can do
is lowered to its maximum speed. The reading's t_ns is None (= when it was read, up to 5 % of a period
after the conversion ended).

Defaults (the datasheet's own pseudo code, p. 27): 18-bit / 100 ms conversion, 100 ms rate, gain 3.
Full scale at 18 bit is 262143 counts = 262143 x 0.6 / 3 = about 52 klx, and 1000 lx is about 5000
counts, so indoor light is far from saturation and the 18-bit resolution is 0.0004 % of full scale.
When a sample hits full scale no lux is emitted (the counts are still logged).

No software reset. MAIN_CTRL.SW_RESET is not used: Adafruit's LTR390 driver (Adafruit_LTR390.cpp) comments
"this write will fail because it resets before acking?" and "Missing ACK from above soft-reset cause
permanent bus issue". configure() instead writes the datasheet's reset values explicitly, as Adafruit's
CircuitPython driver does: MAIN_CTRL = 0 (standby), MEAS_RATE and GAIN (the configured values), INT_CFG =
0x10 (LS_INT_EN = 0, so the open-drain INT pin never asserts), INT_PST = 0, upper threshold 0x0FFFFF
(0x21-0x23 = FF FF 0F), lower threshold 0 (0x24-0x26), then MAIN_CTRL = 0x02 (ALS enable). MAIN_CTRL,
MEAS_RATE, GAIN, INT_CFG and INT_PST are read back and compared; a mismatch is a SensorError.

PART_ID (datasheet 6.4): the high nibble is the part number (0xB), the low nibble the silicon revision, so
probe() accepts 0xB0-0xBF and the full value is logged in the config dict.
"""

from ..driver import Driver, Reading, SensorError, wait_until

ADDRESS = 0x53

REG_MAIN_CTRL = 0x00
REG_MEAS_RATE = 0x04
REG_GAIN = 0x05
REG_PART_ID = 0x06
REG_MAIN_STATUS = 0x07
REG_ALS_DATA_0 = 0x0D
REG_INT_CFG = 0x19
REG_INT_PST = 0x1A
PART_ID_HIGH = 0xB0  # PART_ID[7:4]; [3:0] is the revision
REG_THRESH_UP = 0x21
REG_THRESH_LOW = 0x24

CTRL_STANDBY = 0x00
CTRL_ALS_ACTIVE = 0x02  # ALS/UVS enable = 1, UVS_Mode = 0 (ALS)
STATUS_DATA = 0x08
INT_CFG_OFF = 0x10  # reset value: ALS channel selected, LS_INT_EN = 0
BLOCK_LEN = REG_ALS_DATA_0 + 3 - REG_MAIN_STATUS  # MAIN_STATUS .. ALS_DATA_2

GAIN = {1: 0b000, 3: 0b001, 6: 0b010, 9: 0b011, 18: 0b100}
# resolution bits -> (register code, conversion time in ms, Int in eighths of 100 ms)
RESOLUTION = {20: (0b000, 400, 32), 19: (0b001, 200, 16), 18: (0b010, 100, 8),
              17: (0b011, 50, 4), 16: (0b100, 25, 2), 13: (0b101, 12.5, 1)}
RATE_MS = {25: 0b000, 50: 0b001, 100: 0b010, 200: 0b011, 500: 0b100, 1000: 0b101, 2000: 0b110}


class LTR390(Driver):
    MODEL = "LTR390"
    ADDRESSES = (ADDRESS,)
    DEFAULTS = {"gain": 3, "resolution_bits": 18, "rate_ms": 100}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._gain = self.choice("gain", GAIN)
        res = self.choice("resolution_bits", RESOLUTION)
        rate = self.choice("rate_ms", RATE_MS)
        self._meas_rate = (res[0] << 4) | rate
        self._int8 = res[2]
        self._full_scale = (1 << self.settings["resolution_bits"]) - 1
        self._cycle_s = max(self.settings["rate_ms"], res[1]) / 1000.0
        self.period_s = 0.0  # the data-status bit paces the loop

    def probe(self):
        try:
            return self.rd8(REG_PART_ID) & 0xF0 == PART_ID_HIGH
        except OSError:
            return False

    def configure(self):
        self.wr(REG_MAIN_CTRL, CTRL_STANDBY)
        self.wr(REG_MEAS_RATE, self._meas_rate)
        self.wr(REG_GAIN, self._gain)
        self.wr(REG_INT_CFG, INT_CFG_OFF)
        self.wr(REG_INT_PST, 0x00)
        self.wr(REG_THRESH_UP, bytes([0xFF, 0xFF, 0x0F]))
        self.wr(REG_THRESH_LOW, bytes([0x00, 0x00, 0x00]))
        status = self.rd8(REG_MAIN_STATUS)  # power-on bit (5) is cleared by this read
        self.wr(REG_MAIN_CTRL, CTRL_ALS_ACTIVE)
        self.clock.sleep(0.010)  # wake-up from standby: 5 ms typ., 10 ms max
        back = {"main_ctrl": self.rd8(REG_MAIN_CTRL), "meas_rate": self.rd8(REG_MEAS_RATE),
                "als_gain": self.rd8(REG_GAIN), "int_cfg": self.rd8(REG_INT_CFG), "int_pst": self.rd8(REG_INT_PST)}
        want = {"main_ctrl": CTRL_ALS_ACTIVE, "meas_rate": self._meas_rate, "als_gain": self._gain,
                "int_cfg": INT_CFG_OFF, "int_pst": 0x00}
        if back != want:
            raise SensorError(f"{self.MODEL}: read-back {back} differs from written {want}")
        return {
            "mode": "ALS, data-status polling",
            "gain": self.settings["gain"],
            "resolution_bits": self.settings["resolution_bits"],
            "rate_ms": self.settings["rate_ms"],
            "cycle_s": self._cycle_s,
            "lux": "0.6 x ALS / (gain x Int) x Wfac, Wfac = 1",
            "status_at_configure": status,
            **back,
            "part_id": self.rd8(REG_PART_ID),
        }

    def measure(self, t_ns):
        yield 0.9 * self._cycle_s
        block = []

        def ready():
            block[:] = self.rd(REG_MAIN_STATUS, BLOCK_LEN)
            return block[0] & STATUS_DATA

        yield from wait_until(ready, 0.05 * self._cycle_s, 3 * self._cycle_s, "LTR390 data status")
        i = REG_ALS_DATA_0 - REG_MAIN_STATUS
        counts = block[i] | (block[i + 1] << 8) | ((block[i + 2] & 0x0F) << 16)
        out = [Reading("als_counts", counts, counts)]
        if counts < self._full_scale:
            lux = counts * 48 / (10 * self.settings["gain"] * self._int8)
            out.append(Reading("lux", lux, None))
        return out

    def shutdown(self):
        self.wr(REG_MAIN_CTRL, CTRL_STANDBY)
