"""TI TMAG5273 3-axis Hall sensor (SparkFun SEN-23880), host-triggered conversions.

Datasheet: TI SLYS045C (June 2021, revised April 2026); sections and tables are that document's. Reference library (not depended on):
SparkFun_TMAG5273_Arduino_Library.

Which chip is on the board: SparkFun's page and shop listings give address 0x35 and +-40 / +-80 mT
at 820 / 410 LSB/mT, i.e. a TMAG5273A1 (x1 range family). SparkFun's library docs mention 0x22
(B1). Nothing is assumed: configure() reads DEVICE_ID (0Dh) VER bits 1:0 (Table 8-16: 1 = +-40/+-80 mT,
2 = +-133/+-266 mT) and MANUFACTURER_ID (0Eh/0Fh = 49h/54h) and scales with the range that VER says;
the version and the ranges go in the returned dict. ADDRESSES holds the four factory addresses
(Table 6-2: A 35h, B 22h, C 78h, D 44h; the A2/B2/C2/D2 parts use the same ones). The I2C_ADDRESS
register is never written: a programmed address does not survive power-off (8.1.13).

The chip has no reset command, so configure() writes every configuration register explicitly in
one auto-incrementing burst starting at 00h (6.5.1.3.1), OPERATING_MODE = standby among them, which
also stops a continuous mode left over from a crashed session:
  00h DEVICE_CONFIG_1  = CONV_AVG << 2 (bits 4:2; 0..5 = 1..32x), I2C_RD = 0 (standard 3-byte
                         read), CRC_EN = 0, MAG_TEMPCO = 0                         (Table 8-3)
  01h DEVICE_CONFIG_2  = 10h: LP_LN = 1 (low noise), glitch filter on, TRIGGER_MODE = 0 (conversion
                         starts at an I2C command bit), OPERATING_MODE = 00 (standby/trigger) (8-4)
  02h SENSOR_CONFIG_1  = 70h: MAG_CH_EN = 0111 (X, Y, Z), SLEEPTIME = 0                     (8-5)
  03h SENSOR_CONFIG_2  = 03h with range_high else 00h: X_Y_RANGE, Z_RANGE, no angle engine (8-6)
  04h-06h X/Y/Z_THR_CONFIG = 0 (no threshold comparison)                                   (8-7..9)
  07h T_CONFIG         = 01h: T_CH_EN = 1, no temperature threshold                         (8-10)
  08h INT_CONFIG_1     = 01h: no interrupt, MASK_INTB = 1 (the INT pin is ignored)          (8-11)
  09h-0Bh MAG_GAIN_CONFIG, MAG_OFFSET_CONFIG_1/2 = 0
The twelve registers are read back and compared.

CONV_STATUS bit 4 (POR) is R/W1C and resets to 1: it says the registers are at their defaults. configure()
clears it by writing 10h to 18h after the burst, then reads CONV_STATUS and takes SET_COUNT (bits 7:5) from
that read as the count already seen, so the first sample after a configure also has to show a fresh
SET_COUNT. measure() raises a SensorError when the CONV_STATUS byte it read has POR set (a brown-out put
the registers back to defaults); the scheduler then re-configures after repeated failures.

Sample path: standby mode + I2C trigger. The trigger is the MSB of the register-address byte of any
write (6.5.1.3.1, Fig. 6-7); measure() writes DEVICE_CONFIG_2 with that bit set (the same value, so
nothing changes but the conversion starts), waits tstart_measure + the conversion time, and reads
T, X, Y, Z (10h-17h) plus CONV_STATUS (18h) in one 9-byte burst. A sample is accepted only if
RESULT_STATUS (bit 0) is set AND the rolling SET_COUNT (bits 7:5) has moved since the previous
accepted sample, so a stale buffer from the last conversion can never be logged twice
(`check_set_count`: False for the bench if SET_COUNT turns out not to advance in trigger mode).
DIAG_STATUS (bit 1) is logged as a `status` row when set; it is not fatal (an unconnected INT pin
can raise it).

Timing (5.11): tstart_measure = 70 us; tmeasure = 25 us * (CONV_AVG_factor + 1) for one channel,
+ 25 us * CONV_AVG_factor per extra channel, so XYZ = 25 + 75 * factor and, taking the temperature
channel as one more (the datasheet only says it is free at 1x), 25 + 100 * factor us. The wait is 1.5x
that sum (the datasheet gives no clock tolerance). Early reads are retried every 1 ms, 5 times.

Scaling (Equation 10, Fig. 6-15): B = raw / 2^16 * 2 * BR mT with raw 16-bit two's complement and
BR the range in mT (820 LSB/mT at 40 mT, 410 at 80 mT in Table 5.7); uT = raw * BR * 1000 / 32768.
Temperature (Equation 12, Table 5.6): T = 25 + (raw - 17508) / 58 degC, raw two's complement.
"""

from ..driver import Driver, Reading, SensorError, signed

REG_DEVICE_CONFIG_1 = 0x00
REG_DEVICE_CONFIG_2 = 0x01
REG_DEVICE_ID = 0x0D
REG_MANUFACTURER_ID_LSB = 0x0E
REG_T_MSB = 0x10
REG_CONV_STATUS = 0x18
CONV_POR = 0x10  # CONV_STATUS bit 4, R/W1C
TRIGGER = 0x80

MANUFACTURER_ID = 0x5449
DC2_STANDBY_TRIGGER_LN = 0x10
SENSOR_CONFIG_1 = 0x70
T_CONFIG = 0x01
INT_CONFIG_1 = 0x01
N_CONFIG = 12  # registers 00h-0Bh

RESULT_STATUS = 0x01
DIAG_STATUS = 0x02

# VER (DEVICE_ID bits 1:0) -> (low range, high range) in mT, Table 8-16 / 6-3.
VERSION_RANGES = {1: (40, 80), 2: (133, 266)}
CONV_AVG = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}
T0_LSB = 17508
T_LSB_PER_C = 58
START_MEASURE_US = 70
MARGIN = 1.5
RETRY_S = 0.001
RETRIES = 5


def conversion_us(avg_factor, channels=4):
    """tstart_measure + tmeasure for `channels` enabled channels (T counted as one), microseconds."""
    return START_MEASURE_US + 25 + 25 * avg_factor * channels


class TMAG5273(Driver):
    MODEL = "TMAG5273"
    ADDRESSES = (0x35, 0x22, 0x78, 0x44)  # A1, B1, C1, D1 (Table 6-2); SparkFun SEN-23880 ships 0x35
    DEFAULTS = {"rate_hz": 20.0, "conv_avg": 32, "range_high": False, "check_set_count": True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.avg_bits = self.choice("conv_avg", CONV_AVG)
        self.range_high = int(self.choice("range_high", {False: 0, True: 1}))
        self.check_set_count = self.choice("check_set_count", {False: False, True: True})
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        self.wait_s = MARGIN * conversion_us(self.settings["conv_avg"]) / 1e6
        if self.wait_s + RETRIES * RETRY_S > self.period_s:
            raise ValueError(f"TMAG5273: a {self.wait_s * 1e3:.1f} ms conversion does not fit {self.settings['rate_hz']} Hz")
        self.range_mt = None  # known once configure() has read DEVICE_ID
        self.last_count = None

    def read_ids(self):
        buf = self.rd(REG_DEVICE_ID, 3)
        return buf[0] & 0x03, buf[1] | (buf[2] << 8)

    def probe(self):
        try:
            version, manufacturer = self.read_ids()
        except OSError:
            return False
        return manufacturer == MANUFACTURER_ID and version in VERSION_RANGES

    def configure(self):
        version, manufacturer = self.read_ids()
        if manufacturer != MANUFACTURER_ID:
            raise SensorError(f"TMAG5273 at 0x{self.address:02X}: manufacturer ID 0x{manufacturer:04X}, not 0x{MANUFACTURER_ID:04X}")
        if version not in VERSION_RANGES:
            raise SensorError(f"TMAG5273 at 0x{self.address:02X}: DEVICE_ID version {version} is reserved")
        ranges = VERSION_RANGES[version]
        self.range_mt = ranges[self.range_high]
        want = [
            self.avg_bits << 2,
            DC2_STANDBY_TRIGGER_LN,
            SENSOR_CONFIG_1,
            0x03 if self.range_high else 0x00,
            0, 0, 0,
            T_CONFIG,
            INT_CONFIG_1,
            0, 0, 0,
        ]
        self.wr(REG_DEVICE_CONFIG_1, bytes(want))
        got = list(self.rd(REG_DEVICE_CONFIG_1, N_CONFIG))
        if got != want:
            raise SensorError(f"TMAG5273 at 0x{self.address:02X}: registers read back {got}, wrote {want}")
        self.wr(REG_CONV_STATUS, CONV_POR)  # write 1 to clear POR
        status = self.rd(REG_CONV_STATUS, 1)[0]
        if status & CONV_POR:  # named here, instead of "power-on reset seen" on every cycle
            raise SensorError(f"TMAG5273 at 0x{self.address:02X}: POR flag did not clear (CONV_STATUS 0x{status:02X})")
        self.last_count = status >> 5
        return {
            "version": f"{'A1/B1/C1/D1' if version == 1 else 'A2/B2/C2/D2'} family (DEVICE_ID VER = {version})",
            "ranges_mT": list(ranges),
            "range_mT": self.range_mt,
            "conv_avg": self.settings["conv_avg"],
            "rate_hz": self.settings["rate_hz"],
            "mode": "standby + I2C trigger, XYZ + T",
            "wait_ms": self.wait_s * 1e3,
            "check_set_count": self.check_set_count,
            "device_config_1": got[0],
            "device_config_2": got[1],
            "sensor_config_1": got[2],
            "sensor_config_2": got[3],
            "conv_status": status,
        }

    def measure(self, t_ns):
        self.bus.write(self.address, bytes([TRIGGER | REG_DEVICE_CONFIG_2, DC2_STANDBY_TRIGGER_LN]))
        now = yield self.wait_s
        attempt = 0
        while True:
            buf = self.rd(REG_T_MSB, 9)
            status = buf[8]
            if status & CONV_POR:
                raise SensorError(f"TMAG5273 at 0x{self.address:02X}: power-on reset seen: registers back to defaults")
            count = status >> 5
            fresh = not self.check_set_count or self.last_count is None or count != self.last_count
            if status & RESULT_STATUS and fresh:
                break
            if attempt == RETRIES:
                raise SensorError(f"TMAG5273 at 0x{self.address:02X}: no new conversion after {self.wait_s + RETRIES * RETRY_S:.3f} s (CONV_STATUS 0x{status:02X})")
            attempt += 1
            now = yield RETRY_S
        self.last_count = count
        out = []
        for i, axis in enumerate("xyz"):
            raw = signed((buf[2 + 2 * i] << 8) | buf[3 + 2 * i], 16)
            out.append(Reading(f"mag_{axis}_uT", raw * self.range_mt * 1000.0 / 32768.0, raw, now))
        raw_t = signed((buf[0] << 8) | buf[1], 16)
        out.append(Reading("temperature_C", 25.0 + (raw_t - T0_LSB) / T_LSB_PER_C, raw_t, now))
        if status & DIAG_STATUS:
            out.append(Reading("diag_status", 1, 1, now, "status"))
        return out
