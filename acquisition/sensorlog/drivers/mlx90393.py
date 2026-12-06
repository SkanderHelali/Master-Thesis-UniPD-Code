"""Melexis MLX90393 3-axis magnetometer (Adafruit 4022), single-measurement mode.

Datasheet: Melexis 3901090393 Rev 012 (Nov 18, 2025). Section numbers below are that document's.

Protocol (15.1, 15.4): every command is an I2C write of the command bytes followed by a repeated
start and a read that begins with the STATUS byte (BURST|WOC|SM|ERROR|SED|RS|D1|D0, Table 12).
`Driver.bus.write_read` is exactly that. The ERROR bit (0x10) is checked on every answer.
  EX 0x80 exit, RT 0xF0 reset, SM 0x30|zyxt start single measurement, RM 0x40|zyxt read
  measurement (status, then T, X, Y, Z as big-endian 16 bit words, absent ones skipped),
  RR 0x50 + (reg << 2) -> status, 2 data bytes, WR 0x60 + D15..8 + D7..0 + (reg << 2) -> status.

configure(): EX, wait 1 ms, RT, wait 5 ms (the datasheet asks for 1.5 ms after RT, 15.4.1.2);
then every register the driver relies on is written with WR and read back with RR:
  0x00  bits 8 BIST = 0, 7 Z_SERIES = 0, 6:4 GAIN_SEL, 3:0 HALLCONF = 0xC; bits 15:9 (ANA_RESERVED_LOW,
        factory trim) are preserved from the RR (Fig. 23, 16.2)
  0x01  TRIG_INT = 0, WOC_DIFF = 0, EXT_TRIG = 0, TCMP_EN = 0, BURST_SEL = 0, BURST_DATA_RATE = 0;
        COMM_MODE (bits 14:13) preserved (Fig. 23)
  0x02  RES_Z/RES_Y/RES_X = RES (bits 10:9 / 8:7 / 6:5), DIG_FILT bits 4:2, OSR bits 1:0, OSR2 bits 12:11
  0x04, 0x05, 0x06  OFFSET_X/Y/Z = 0 (the NVRAM could hold a stored offset; the raw counts are logged)
Burst, wake-on-change and the external trigger are never started, so every sample is one host-issued
SM: no duplicates by construction.

Conversion time (section 5, "Main Oscillator & Derived Timings"), in microseconds:
  TCONVM = 67 + 64 * 2^OSR * (2 + 2^DIG_FILT)     one axis
  TCONVT = 67 + 192 * 2^OSR2                        temperature
  TCONV_SMM = TSTBY + TACTIVE + m * TCONVM + TCONVT + TCONV_END, with m = 3 axes here.
measure() waits that time with the oscillator-dependent terms +10 % (TOSC trim and thermal drift
are +-5 % each) and the datasheet maxima for TSTBY/TACTIVE/TCONV_END, then RM. The status byte has
no data-ready bit, but the ERROR bit is set "when the master is reading back data while the DRDY
flag is low" (15.2), so an RM that answers ERROR is retried after 2 ms, at most 5 times.

Timestamps: every reading is stamped with the cycle start `t_ns`, when SM was issued -- the
host-triggered acquisition start, as in the other one-shot drivers -- not with the time of the RM
step that fetches the result.

Forbidden filter pairs: Table 19 lists (OSR, DIG_FILT) = (0, 0), (1, 0) and (0, 1) as not allowed
with HALLCONF = 0xC; __init__ rejects all three.

TREF: register 0x24 (outside the datasheet's customer map; assumed, following Adafruit's driver: Adafruit's
CircuitPython driver reads it, citing Melexis' temperature-compensation note) holds the per-unit
reference temperature word. configure() reads it with RR and logs it in the config dict and in
`calibration()` as ("TREF", value), so the per-unit temperature reference can be applied offline.

Scaling: the datasheet's Table 17 (HALLCONF = 0xC, TC off, 25 degC), in uT/LSB per GAIN_SEL and RES,
X/Y and Z separately, kept here as integers in nT/LSB. Output format (Table 21, TCMP_EN = 0): RES 0, 1
two's complement; RES 2 unsigned with 0 uT = 2^15; RES 3 unsigned with 0 uT = 2^14. Temperature
(11): T = 25 + (raw - 46244) / 45.2 degC, raw unsigned.

The chip has no ID register and no serial number: probe() only checks that something answers an EX
with a clean status byte.
"""

from ..driver import Driver, Reading, SensorError, signed

CMD_EX = 0x80
CMD_RT = 0xF0
CMD_SM = 0x30
CMD_RM = 0x40
CMD_RR = 0x50
CMD_WR = 0x60
ZYXT_ALL = 0x0F

ST_ERROR = 0x10
ST_SM_MODE = 0x20

REG_CONF1 = 0x00
REG_CONF2 = 0x01
REG_CONF3 = 0x02
REG_OFFSET_X = 0x04
REG_OFFSET_Y = 0x05
REG_OFFSET_Z = 0x06
REG_SENS_TC = 0x03  # SENS_TC_LT (7:0) and SENS_TC_HT (15:8): the factory temperature-compensation trims
REG_TREF = 0x24
HALLCONF = 0x0C

# GAIN_SEL -> (RES 0..3) sensitivity in nT/LSB, Table 17 (X/Y, then Z).
SENS_XY = (
    (751, 1502, 3004, 6009), (601, 1202, 2403, 4840), (451, 901, 1803, 3605), (376, 751, 1502, 3004),
    (300, 601, 1202, 2403), (250, 501, 1001, 2003), (200, 401, 801, 1602), (150, 300, 601, 1202),
)
SENS_Z = (
    (1210, 2420, 4840, 9680), (968, 1936, 3872, 7744), (726, 1452, 2904, 5808), (605, 1210, 2420, 4840),
    (484, 968, 1936, 3872), (403, 807, 1613, 3227), (323, 645, 1291, 2581), (242, 484, 968, 1936),
)
UNSIGNED_ZERO = {2: 1 << 15, 3: 1 << 14}  # Table 21; RES 0 and 1 are two's complement
T25_LSB = 46244
T_LSB_PER_C = 45.2

T_STBY_MAX_US = 264
T_ACTIVE_MAX_US = 432
T_END_MAX_US = 120
OSC_MARGIN = 1.10
RETRY_S = 0.002
RETRIES = 5
FORBIDDEN_FILTERS = ((0, 0), (1, 0), (0, 1))  # (OSR, DIG_FILT), Table 19 with HALLCONF 0xC


def conversion_us(osr, dig_filt, osr2, axes=3):
    """TCONV_SMM, with the nominal oscillator terms, in microseconds (section 5)."""
    tconvm = 67 + 64 * 2**osr * (2 + 2**dig_filt)
    tconvt = 67 + 192 * 2**osr2
    return 220 + 360 + axes * tconvm + tconvt + 100


def wait_s(osr, dig_filt, osr2, axes=3):
    tconvm = 67 + 64 * 2**osr * (2 + 2**dig_filt)
    tconvt = 67 + 192 * 2**osr2
    return (T_STBY_MAX_US + T_ACTIVE_MAX_US + T_END_MAX_US + OSC_MARGIN * (axes * tconvm + tconvt)) / 1e6


class MLX90393(Driver):
    MODEL = "MLX90393"
    # -014 parts (Adafruit since 2023) are 0x18-0x1B, -011 parts (older boards) 0x0C-0x0F.
    ADDRESSES = (0x18, 0x19, 0x1A, 0x1B, 0x0C, 0x0D, 0x0E, 0x0F)
    DEFAULTS = {"rate_hz": 20.0, "gain_sel": 7, "res": 0, "dig_filt": 4, "osr": 3, "osr2": 0}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gain = self.choice("gain_sel", {g: g for g in range(8)})
        self.res = self.choice("res", {r: r for r in range(4)})
        self.dig_filt = self.choice("dig_filt", {d: d for d in range(8)})
        self.osr = self.choice("osr", {o: o for o in range(4)})
        self.osr2 = self.choice("osr2", {o: o for o in range(4)})
        if (self.osr, self.dig_filt) in FORBIDDEN_FILTERS:
            raise ValueError(f"MLX90393: (osr, dig_filt) = ({self.osr}, {self.dig_filt}) is not allowed with HALLCONF 0xC "
                             "(datasheet Table 19; (0, 0) is also the illegal default, 16.2)")
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        self.conv_wait_s = wait_s(self.osr, self.dig_filt, self.osr2)
        if self.conv_wait_s + RETRIES * RETRY_S > self.period_s:
            raise ValueError(f"MLX90393: a {self.conv_wait_s * 1e3:.1f} ms conversion does not fit {self.settings['rate_hz']} Hz")
        self.sens_xy = SENS_XY[self.gain][self.res]
        self.sens_z = SENS_Z[self.gain][self.res]
        self.zero = UNSIGNED_ZERO.get(self.res)
        self.need_exit = False
        self.tref = None
        self.sens_tc = None

    def cmd(self, data, extra=0):
        """One command: the answer's status byte checked, the rest returned."""
        buf = self.bus.write_read(self.address, bytes(data), 1 + extra)
        if buf[0] & ST_ERROR:
            raise SensorError(f"MLX90393 at 0x{self.address:02X}: command 0x{data[0]:02X} answered status 0x{buf[0]:02X} (ERROR)")
        return buf

    def read_word(self, reg):
        buf = self.cmd([CMD_RR, reg << 2], 2)
        return (buf[1] << 8) | buf[2]

    def write_word(self, reg, value):
        self.cmd([CMD_WR, value >> 8, value & 0xFF, reg << 2])

    def probe(self):
        try:
            return not self.bus.write_read(self.address, bytes([CMD_EX]), 1)[0] & ST_ERROR
        except OSError:
            return False

    def configure(self):
        self.cmd([CMD_EX])
        self.clock.sleep(0.001)
        try:
            self.cmd([CMD_RT])  # §15.1 says RT returns no status byte, §15.4.1.2 shows one: either way
        except (OSError, SensorError):  # the register reads below prove the chip is alive
            pass
        self.clock.sleep(0.005)
        # Melexis-area words (read-only, 0x20-0x3F): TREF is named but undocumented, and SENS_TC
        # holds the temperature-compensation trims. Logged for offline compensation; a refusal to
        # read either must not keep the unit from logging.
        self.tref = self.sens_tc = None
        try:
            self.tref = self.read_word(REG_TREF)
            self.sens_tc = self.read_word(REG_SENS_TC)
        except SensorError:
            pass
        conf1 = (self.read_word(REG_CONF1) & 0xFE00) | (self.gain << 4) | HALLCONF
        conf2 = self.read_word(REG_CONF2) & 0x6000  # keep COMM_MODE only
        conf3 = (self.osr2 << 11) | (self.res << 9) | (self.res << 7) | (self.res << 5) | (self.dig_filt << 2) | self.osr
        want = {REG_CONF1: conf1, REG_CONF2: conf2, REG_CONF3: conf3, REG_OFFSET_X: 0, REG_OFFSET_Y: 0, REG_OFFSET_Z: 0}
        for reg, value in want.items():
            self.write_word(reg, value)
        got = {reg: self.read_word(reg) for reg in want}
        if got != want:
            raise SensorError(f"MLX90393 at 0x{self.address:02X}: registers read back {got}, wrote {want}")
        self.need_exit = False
        return {
            "mode": "single measurement, zyxt=0xF",
            "rate_hz": self.settings["rate_hz"],
            "gain_sel": self.gain, "res": self.res, "dig_filt": self.dig_filt, "osr": self.osr, "osr2": self.osr2,
            "hallconf": HALLCONF,
            "reg_0x24_tref": self.tref,
            "conversion_nominal_ms": conversion_us(self.osr, self.dig_filt, self.osr2) / 1e3,
            "wait_ms": self.conv_wait_s * 1e3,
            "sens_xy_nT_per_lsb": self.sens_xy, "sens_z_nT_per_lsb": self.sens_z,
            "reg_0x00": got[REG_CONF1], "reg_0x01": got[REG_CONF2], "reg_0x02": got[REG_CONF3],
        }

    def calibration(self):
        return [(name, value) for name, value in (("TREF", self.tref), ("SENS_TC", self.sens_tc)) if value is not None]

    def measure(self, t_ns):
        if self.need_exit:  # a previous cycle died mid-conversion: leave whatever mode the chip is in
            self.cmd([CMD_EX])
            self.need_exit = False
        self.need_exit = True
        status = self.cmd([CMD_SM | ZYXT_ALL])[0]
        if not status & ST_SM_MODE:
            raise SensorError(f"MLX90393 at 0x{self.address:02X}: SM rejected (status 0x{status:02X})")
        yield self.conv_wait_s
        attempt = 0
        while True:
            buf = self.bus.write_read(self.address, bytes([CMD_RM | ZYXT_ALL]), 9)
            if not buf[0] & ST_ERROR:
                break
            if attempt == RETRIES:
                raise SensorError(f"MLX90393 at 0x{self.address:02X}: no data after {self.conv_wait_s + RETRIES * RETRY_S:.3f} s (status 0x{buf[0]:02X})")
            attempt += 1
            yield RETRY_S
        self.need_exit = False
        raw_t = (buf[1] << 8) | buf[2]
        out = []
        for i, axis in enumerate("xyz"):
            word = (buf[3 + 2 * i] << 8) | buf[4 + 2 * i]
            raw = signed(word, 16) if self.zero is None else word - self.zero
            sens = self.sens_z if axis == "z" else self.sens_xy
            out.append(Reading(f"mag_{axis}_uT", raw * sens / 1000.0, raw, t_ns))
        out.append(Reading("temperature_C", 25.0 + (raw_t - T25_LSB) / T_LSB_PER_C, raw_t, t_ns))
        return out
