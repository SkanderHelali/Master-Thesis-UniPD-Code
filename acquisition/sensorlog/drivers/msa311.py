"""MEMSensing MSA311 3-axis accelerometer (Adafruit 5309), 12-bit, normal mode, time-paced reads.

Sources: MSA311 Digital Tri-axial Accelerometer data sheet, Ver. 1.1 (MEMSensing Microsystems,
Mar. 2021): register map §5, register description §6, §4.3 "Sensor Data", tables 3-6, I2C address
table 12 (§7.1). The part has no FIFO (the data sheet never mentions one) and no temperature sensor.

Data-ready, as measured on the bench: NEW_DATA_INT
(register 0x0A bit 0) is a pulse far shorter than a bus transaction. Polled flat out (2280 reads/s,
0.44 ms apart) while the chip converted at its ODR, the bit was seen 0-3 times per second, whatever
INT_LATCH held (0x00, 0x01, 0x09, 0x0F) and whether or not the interrupt was mapped to INT1
(INT_MAP_1): the latch acts on the pin, not on the status bit, and the pin is not wired (STEMMA QT
carries no INT). The data sheet's "reset when register 0x02 or 0x0A is read" is moot for polling.
The data registers, read flat out, changed every 8.14 ms (≈ 123 Hz for a nominal 125 Hz): the chip
converts, only the flag is unusable: using it gave 9 samples in 3 minutes.

So the driver paces itself on the data. After a sample it yields until WAIT_FRACTION (0.95) of an
ODR period has passed since that sample's read, then reads the 6-byte burst 0x02..0x07 and compares
it with the previous sample's bytes; while they are identical it yields POLL_FRACTION (0.05) of a
period and reads again. Pacing below one period keeps the reads from drifting past a conversion
whatever the chip's actual rate; `report` shows the chip's own rate (≈ 123 Hz here), not the nominal
one.

A changed burst is read once more and accepted only when two bursts agree: without that, both units read 127 and 131 Hz at 1.0-1.2 bursts per sample,
more samples than conversions. A burst in progress while the chip rewrites the registers returns
the old X with the new Y and Z (the data sheet: NEW_DATA_INT "is set when z_axis data is ready", so
the axes land in turn), and the next burst then differs again: one conversion, two samples, the
first a mix of two. The accepted sample is stamped with the start of the read that returned it
(uncertainty: one poll step plus up to two bursts, about 2 ms at 125 Hz on a 100 kHz bus; it was
0.4 ms with the flag), at two to three bursts per sample. Bench runs: 120.5 /
126.7 Hz at 400 kHz, 0.7 / 0.3 % of the steps a skipped conversion, no gaps; at 100 kHz, with the bus
75 % busy and up to 20 ms of lateness, 17 % of the conversions were lost.

Identical bursts for REPEAT_POLLS polls (two periods) end the wait anyway: three 12-bit axes
repeating exactly is possible on a still sensor (bench: 146 distinct bursts in 1106 reads over a
second, so a genuine repeat is rare, not impossible), and the burst is emitted as the sample with a
`repeat` row (event `burst`) beside it. A chip that has stopped converting looks the same, so
REPEAT_LIMIT consecutive capped cycles raise SensorError and the scheduler's re-initialisation takes
over; a still sensor cannot reach five in a row.

Interrupt registers are written to zero explicitly (INT_SET_0/1, INT_MAP_0/1, INT_CONFIG, INT_LATCH)
along with OFFSET_X/Y/Z, so nothing is left to the soft reset, and all are read back into the config
row. Data: ACC_n[11:4] in the odd register, ACC_n[3:0] in bits 7:4 of the even one, so the 16-bit
little-endian word is left-justified: digits = int16 >> 4, 12-bit two's complement. Sensitivity
(table 3): 1024 / 512 / 256 / 128 LSB/g at +-2 / 4 / 8 / 16 g. Register 0x11 (power mode in bits
7:6, LOW_POWER_BW in bits 4:1 -- layout confirmed by Adafruit_MSA301.cpp setPowerMode/setBandwidth,
which uses 2 bits at offset 6 and 4 bits at offset 1) is partly taken from that library where the
data sheet's table is only a drawing.
"""

from ..driver import Driver, Reading, SensorError, signed

SOFT_RESET = 0x00
PARTID = 0x01
CHIP_ID = 0x13
OUT_X_L = 0x02
RANGE_REG = 0x0F
ODR_REG = 0x10
POWER_BW = 0x11
SWAP_POLARITY = 0x12
INT_SET_0 = 0x16
INT_SET_1 = 0x17
INT_MAP_0 = 0x19
INT_MAP_1 = 0x1A
INT_CONFIG = 0x20
INT_LATCH = 0x21
OFFSET_X = 0x38
OFFSET_Y = 0x39
OFFSET_Z = 0x3A

RESET_CMD = 0x24  # both "Soft Reset" bits of register 0x00: Linux msa311.c F_SOFT_RESET_I2C (bit 2) + F_SOFT_RESET_SPI (bit 5)
POWER_NORMAL = 0x1E  # PWR_MODE = 00; LOW_POWER_BW = 1111 and the reserved bits as the 0xDE reset value
POLARITY_DEFAULT = 0x06  # register 0x12 reset value (data sheet v1.1)
BURST = 6  # 0x02..0x07
WAIT_FRACTION = 0.95  # of an ODR period, from the last sample's read to the first burst of the next
POLL_FRACTION = 0.05  # between bursts that still match the last sample
REPEAT_POLLS = 40  # two ODR periods of identical bursts: emit the repeat, flagged
REPEAT_LIMIT = 5  # consecutive capped cycles that mean the chip is not converting
CONFIRM_READS = 2  # extra bursts after a changed one, until two agree (a burst can straddle the update)

ODR = {62.5: 0x06, 125: 0x07, 250: 0x08, 500: 0x09}  # register 0x10 ODR[3:0], axes enabled (bits 7:5 = 0)
RANGE = {2: (0, 1024), 4: (1, 512), 8: (2, 256), 16: (3, 128)}  # g -> (FS[1:0], LSB/g), table 3


class MSA311(Driver):
    MODEL = "MSA311"
    ADDRESSES = (0x62,)  # fixed (table 12)
    DEFAULTS = {"odr_hz": 125, "range_g": 2}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.odr_code = self.choice("odr_hz", ODR)
        self.fs_code, self.lsb_per_g = self.choice("range_g", RANGE)
        self.period_s = 0.0
        self.odr_period_s = 1.0 / self.settings["odr_hz"]
        self.last_ns = None
        self.last_data = None
        self.repeats = 0

    def probe(self):
        try:
            return self.rd8(PARTID) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        self.last_ns = self.last_data = None
        self.repeats = 0
        try:
            self.wr(SOFT_RESET, RESET_CMD)
        except OSError:
            pass  # a chip that resets itself may not acknowledge the end of this write; PARTID below decides
        self.clock.sleep(0.010)  # start-up time 3 ms (table 4)
        part = self.rd8(PARTID)
        if part != CHIP_ID:
            raise SensorError(f"MSA311 at 0x{self.address:02X}: PARTID {part:#04x}, expected {CHIP_ID:#04x}")
        self.wr(POWER_BW, POWER_NORMAL)
        self.clock.sleep(0.002)  # wake-up time 1 ms (table 4)
        self.wr(RANGE_REG, self.fs_code)
        self.wr(SWAP_POLARITY, POLARITY_DEFAULT)
        for reg in (INT_SET_0, INT_SET_1, INT_MAP_0, INT_MAP_1, INT_CONFIG, INT_LATCH, OFFSET_X, OFFSET_Y, OFFSET_Z):
            self.wr(reg, 0x00)  # not left to the reset: no interrupts, no routing, no stored offset
        self.wr(ODR_REG, self.odr_code)
        self.clock.sleep(2 * self.odr_period_s)
        self.last_data = self.rd(OUT_X_L, BURST)  # the settling's leftover: the first sample must differ from it
        self.last_ns = self.clock.monotonic_ns()
        return {
            "odr_hz": self.settings["odr_hz"],
            "range_g": self.settings["range_g"],
            "lsb_per_g": self.lsb_per_g,
            "mode": "normal, 12-bit, time-paced reads",
            "partid": self.rd8(PARTID),
            "range_reg": self.rd8(RANGE_REG),
            "odr_reg": self.rd8(ODR_REG),
            "power_bw_reg": self.rd8(POWER_BW),
            "swap_polarity_reg": self.rd8(SWAP_POLARITY),
            "int_set_1_reg": self.rd8(INT_SET_1),
            "int_latch_reg": self.rd8(INT_LATCH),
            "int_map_0_reg": self.rd8(INT_MAP_0),
            "int_map_1_reg": self.rd8(INT_MAP_1),
            "int_config_reg": self.rd8(INT_CONFIG),
            "offset_x_reg": self.rd8(OFFSET_X),
            "offset_y_reg": self.rd8(OFFSET_Y),
            "offset_z_reg": self.rd8(OFFSET_Z),
        }

    def measure(self, t_ns):
        period = self.odr_period_s
        ahead = WAIT_FRACTION * period - (self.clock.monotonic_ns() - self.last_ns) / 1e9
        if ahead > 0:
            yield ahead
        polls = 0
        while True:
            t = self.clock.monotonic_ns()
            data = self.rd(OUT_X_L, BURST)
            if data != self.last_data or polls >= REPEAT_POLLS:
                break
            yield POLL_FRACTION * period
            polls += 1
        repeated = data == self.last_data
        if repeated:
            self.repeats += 1
            if self.repeats >= REPEAT_LIMIT:
                raise SensorError(f"MSA311 at 0x{self.address:02X}: the same burst through {REPEAT_LIMIT} cycles: not converting")
        else:
            self.repeats = 0
            for _ in range(CONFIRM_READS):  # a burst that straddled the update: old X, new Y and Z
                t_again = self.clock.monotonic_ns()
                again = self.rd(OUT_X_L, BURST)
                if again == data:
                    break
                t, data = t_again, again
        self.last_ns, self.last_data = t, data
        out = []
        for axis, k in (("x", 0), ("y", 2), ("z", 4)):
            digits = signed(data[k] | (data[k + 1] << 8), 16) >> 4
            out.append(Reading(f"accel_{axis}_g", digits / self.lsb_per_g, digits, t))
        if repeated:
            out.append(Reading("repeat", 1, None, t, "burst"))
        return out
