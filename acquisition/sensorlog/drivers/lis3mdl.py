"""ST LIS3MDL 3-axis magnetometer (Adafruit 4479), continuous conversion, ultra-high performance.

Datasheet: ST DocID024204 Rev 4 (LIS3MDL);
register map Table 16, bit fields Tables 18-35. Reference library (not depended on): Adafruit
CircuitPython LIS3MDL, whose address and register names agree with the datasheet.

Register sequence (written from the datasheet, nothing trusted from power-on):
  CTRL_REG2 (21h) = 04h  SOFT_RST, then a 20 ms wait (no time is specified; assumed generous)
  CTRL_REG2 (21h) = FS<<5 (FS = 00 for +-4 gauss, Table 25)
  CTRL_REG1 (20h) = TEMP_EN | OM = 11 (UHP, X/Y, Table 21) | DO = ODR code (Table 22) | FAST_ODR = 0
                    | ST = 0   -> FCh at 80 Hz
  CTRL_REG4 (23h) = OMZ = 11 (UHP, Z, Table 31), BLE = 0 -> 0Ch
  CTRL_REG5 (24h) = BDU = 1, FAST_READ = 0 -> 40h
  CTRL_REG3 (22h) = 00h   LP = 0, SIM = 0, MD = 00 continuous conversion (Table 28); last, because
                          this write starts the conversions. The reset value is 03h (power-down).
The five control registers are read back and compared; a mismatch is a SensorError.

Data path: the poll is a 1-byte read of STATUS_REG (27h). Only when ZYXDA (bit 3) is set are the
six axis bytes (OUT_X_L..OUT_Z_H, 28h-2Dh) read, in one transaction with SUB MSb = 1 for
auto-increment (section 5.1.1), and then the two temperature bytes (TEMP_OUT_L/H, 2Eh-2Fh) in a
second one. On the silicon the auto-increment wraps from 2Dh back to 28h: an 8-byte read from 28h
returned OUT_X again where TEMP_OUT belongs (raw_t equal to raw_x on both units), so the temperature
has its own read. ZYXDA is
cleared by reading the data, so each emitted sample is a distinct conversion. If ZYXOR (bit 7) is
set in that status byte, a conversion was overwritten before it was read, and the sample carries an
extra `Reading("overrun", 1, None, t, "burst")`.

Scaling: 6842 / 3421 / 2281 / 1711 LSB/gauss at +-4 / 8 / 12 / 16 gauss (Table 3); 1 G = 100 uT,
so uT = raw * 100 / LSB_per_gauss. Temperature: 8 LSB/degC (Table 4); the datasheet gives no
zero point, 0 LSB = 25 degC is taken from ST's lis3mdl_reg.c (lsb / 8.0f + 25.0f), and `raw` carries the truth.
"""

from ..driver import Driver, Reading, SensorError, signed

WHO_AM_I = 0x0F
CHIP_ID = 0x3D
CTRL_REG1 = 0x20
CTRL_REG2 = 0x21
CTRL_REG3 = 0x22
CTRL_REG4 = 0x23
CTRL_REG5 = 0x24
STATUS_REG = 0x27
OUT_X_L = 0x28
TEMP_OUT_L = 0x2E

AUTO_INC = 0x80  # MSb of the sub-address (section 5.1.1)
SOFT_RST = 0x04  # CTRL_REG2 bit 2

CTRL1_TEMP_EN = 0x80
CTRL1_OM_UHP = 0x60  # OM1:OM0 = 11
CTRL4_OMZ_UHP = 0x0C  # OMZ1:OMZ0 = 11
CTRL5_BDU = 0x40
CTRL3_CONTINUOUS = 0x00
ZYXDA = 0x08
ZYXOR = 0x80

# odr_hz -> DO[2:0] (Table 22); FAST_ODR stays 0, so 80 Hz is the ceiling in UHP.
ODR = {0.625: 0, 1.25: 1, 2.5: 2, 5: 3, 10: 4, 20: 5, 40: 6, 80: 7}
# range_gauss -> (FS[1:0], LSB/gauss), Tables 3 and 25.
RANGE = {4: (0, 6842), 8: (1, 3421), 12: (2, 2281), 16: (3, 1711)}
TEMP_LSB_PER_C = 8
TEMP_ZERO_C = 25.0


class LIS3MDL(Driver):
    MODEL = "LIS3MDL"
    ADDRESSES = (0x1C, 0x1E)  # SDO/SA1 to GND / to Vdd_IO (section 5.1.1); Adafruit ships 0x1C
    DEFAULTS = {"odr_hz": 80, "range_gauss": 4}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.do_bits = self.choice("odr_hz", ODR)
        self.fs_bits, self.lsb_per_gauss = self.choice("range_gauss", RANGE)
        self.odr_period_s = 1.0 / float(self.settings["odr_hz"])
        self.period_s = 0.0  # self-paced: phase-locked polling in measure()
        self.last_ns = None

    def probe(self):
        try:
            return self.rd8(WHO_AM_I) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        if self.rd8(WHO_AM_I) != CHIP_ID:
            raise SensorError(f"LIS3MDL at 0x{self.address:02X}: WHO_AM_I is not 0x{CHIP_ID:02X}")
        self.wr(CTRL_REG2, SOFT_RST)
        self.clock.sleep(0.020)
        want = {
            CTRL_REG2: self.fs_bits << 5,
            CTRL_REG1: CTRL1_TEMP_EN | CTRL1_OM_UHP | (self.do_bits << 2),
            CTRL_REG4: CTRL4_OMZ_UHP,
            CTRL_REG5: CTRL5_BDU,
            CTRL_REG3: CTRL3_CONTINUOUS,  # last: starts the conversions
        }
        for reg, value in want.items():
            self.wr(reg, value)
        got = {reg: self.rd8(reg) for reg in want}
        if got != want:
            raise SensorError(f"LIS3MDL at 0x{self.address:02X}: control registers read back {got}, wrote {want}")
        self.last_ns = None
        return {
            "odr_hz": self.settings["odr_hz"],
            "range_gauss": self.settings["range_gauss"],
            "lsb_per_gauss": self.lsb_per_gauss,
            "mode": "continuous, UHP X/Y/Z, BDU, TEMP_EN",
            "ctrl_reg1": got[CTRL_REG1],
            "ctrl_reg2": got[CTRL_REG2],
            "ctrl_reg3": got[CTRL_REG3],
            "ctrl_reg4": got[CTRL_REG4],
            "ctrl_reg5": got[CTRL_REG5],
        }

    def measure(self, t_ns):
        period = self.odr_period_s
        poll = 0.05 * period
        now = t_ns
        if self.last_ns is not None:
            wait = 0.9 * period - (t_ns - self.last_ns) / 1e9
            if wait > 0:
                now = yield wait
        waited = 0.0
        while True:
            status = self.rd8(STATUS_REG)
            if status & ZYXDA:
                break
            if waited >= 3 * period:
                raise SensorError(f"LIS3MDL at 0x{self.address:02X}: no new sample after {3 * period:g} s")
            now = yield poll
            waited += poll
        buf = self.rd(AUTO_INC | OUT_X_L, 6)
        tb = self.rd(AUTO_INC | TEMP_OUT_L, 2)  # its own read: the pointer wraps 2Dh -> 28h (docstring)
        self.last_ns = now
        out = []
        for i, axis in enumerate("xyz"):
            raw = signed(buf[2 * i] | (buf[1 + 2 * i] << 8), 16)
            out.append(Reading(f"mag_{axis}_uT", raw * 100.0 / self.lsb_per_gauss, raw, now))
        raw_t = signed(tb[0] | (tb[1] << 8), 16)
        out.append(Reading("temperature_C", TEMP_ZERO_C + raw_t / TEMP_LSB_PER_C, raw_t, now))
        if status & ZYXOR:
            out.append(Reading("overrun", 1, None, now, "burst"))
        return out
