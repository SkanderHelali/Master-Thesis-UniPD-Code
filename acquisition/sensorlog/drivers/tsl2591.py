"""ams TSL2591 light-to-digital converter (Adafruit 1980), one enable-to-valid integration per sample.

Sources: ams "TSL2591 Datasheet", Apr. 2013 (ams163.5): register map p. 10, COMMAND p. 11, ENABLE
p. 12, CONTROL p. 13, STATUS p. 16, data registers p. 17, characteristics p. 5 (integration step
95/101/108 ms, gain scaling 1 / 25 / 428 / 9876); lux and the enable/disable-per-reading pattern from
Adafruit_TSL2591 (Adafruit_TSL2591.cpp, calculateLux() and getFullLuminosity()).

Distinct integrations. The datasheet defines STATUS.AVALID (bit 0) as "the ADC channels have completed
an integration cycle since the AEN bit was asserted": it is a latch tied to AEN, not a flag that clears
when the data are read. In free-running mode (AEN left on) it therefore says nothing about whether the
registers hold a conversion not yet read. So every sample here is a fresh enable cycle, as Adafruit's
library does: ENABLE = PON | AEN, wait ATIME steps, confirm AVALID, read, ENABLE = 0 (power off).
The first integration after AEN is the one AVALID reports, so the sample is one complete integration
that started when the enable write was acknowledged (that time is the reading's t_ns). The wait is
timed (steps x 108 ms, the datasheet maximum step, plus margin) and AVALID is then required as a
second condition, so a stale latch can never shorten the wait; if AEN is left on by a failed cycle the
`finally` below switches it off. CONTROL (gain, ATIME) is rewritten before ENABLE at the start of every
cycle, so a power dip that reverted it can never leave lux computed with a gain the chip is not using.

The SRESET write may go unacknowledged (the chip resets while it is being acked; Zephyr's tsl2591.c does
not check the return code of that write), so a NACK there is tolerated and the chip's ID register is read
afterwards instead. The configured CONTROL / ENABLE / PERSIST are read back and compared.

Both channels come from one 4-byte auto-increment read from C0DATAL (the datasheet's own recommendation,
p. 17: the upper-byte shadow registers keep each channel's two bytes consistent, the block read keeps
CH0 and CH1 together). ENABLE.AIEN/NPIEN/SAI are written 0 and pending interrupts are cleared, so the
INT pin stays released.

Lux is Adafruit's "alternate lux calculation 1" (their issue #14):
    cpl = ATIME_ms x AGAIN / 408;  lux = (CH0 - CH1) x (1 - CH1/CH0) / cpl
The datasheet gives no lux equation; 408 is Adafruit's device factor for the bare sensor, so the number
is indicative and the raw counts are the data. No lux is emitted for a saturated channel (CH0/CH1 at
0xFFFF, or CH0 at 37888 for ATIME = 100 ms, the datasheet's maximum count at that setting).
"""

from ..driver import Driver, Reading, SensorError, u16_le, wait_until

ADDRESS = 0x29

CMD = 0xA0  # CMD = 1, TRANSACTION = 01 (normal operation), ADDR in bits 4:0
CMD_CLEAR_ALL_INT = 0xE7  # CMD = 1, TRANSACTION = 11 (special function), 00111: clear ALS + no-persist INT

REG_ENABLE = 0x00
REG_CONFIG = 0x01  # the datasheet's CONTROL register
REG_PERSIST = 0x0C
REG_PID = 0x11
REG_ID = 0x12
REG_STATUS = 0x13
REG_C0DATAL = 0x14
CHIP_ID = 0x50

ENABLE_OFF = 0x00
ENABLE_PON_AEN = 0x03  # PON | AEN; AIEN (4), NPIEN (7), SAI (6) stay 0
SRESET = 0x80
STATUS_AVALID = 0x01

GAIN = {1: 0x00, 25: 0x10, 428: 0x20, 9876: 0x30}  # AGAIN in bits 5:4: low, medium, high, maximum
ATIME_STEPS = {100: 0, 200: 1, 300: 2, 400: 3, 500: 4, 600: 5}  # ATIME code = (ms / 100) - 1
STEP_MAX_S = 0.108  # datasheet p. 5: integration time step 95 / 101 / 108 ms
MARGIN_S = 0.010
LUX_DF = 408.0
SAT_100MS = 37888  # max count at ATIME = 000


class TSL2591(Driver):
    MODEL = "TSL2591"
    ADDRESSES = (ADDRESS,)
    ALIASES = (0x28,)  # also answers plain reads, with 0x13.. (STATUS, ALS data) whatever the pointer; writes NAK (seen on both units)
    DEFAULTS = {"gain": 25, "integration_ms": 100, "rate_hz": 2.0}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._again = self.choice("gain", GAIN)
        self._atime = self.choice("integration_ms", ATIME_STEPS)
        self._wait_s = (self._atime + 1) * STEP_MAX_S + MARGIN_S
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        if self.period_s < self._wait_s + 0.03:
            raise ValueError(f"{self.MODEL}: rate_hz={self.settings['rate_hz']} leaves no time for a {self._wait_s:.3f} s cycle")

    def _rd(self, reg):
        return self.rd8(CMD | reg)

    def _wr(self, reg, value):
        self.wr(CMD | reg, value)

    def probe(self):
        try:
            return self._rd(REG_ID) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        try:
            self._wr(REG_CONFIG, SRESET)  # self-clearing, equivalent to a power-on reset
        except OSError:
            pass  # the chip may reset before it acks; the ID read below proves it is back
        self.clock.sleep(0.05)  # assumed: the datasheet gives no reset time
        chip_id = self._rd(REG_ID)
        if chip_id != CHIP_ID:
            raise SensorError(f"{self.MODEL}: ID {chip_id:#04x} after reset, expected {CHIP_ID:#04x}")
        control = self._again | self._atime
        self._wr(REG_CONFIG, control)
        self._wr(REG_ENABLE, ENABLE_OFF)
        self._wr(REG_PERSIST, 0x00)
        self.bus.write(self.address, bytes([CMD_CLEAR_ALL_INT]))
        back = {"control": self._rd(REG_CONFIG), "enable": self._rd(REG_ENABLE), "persist": self._rd(REG_PERSIST)}
        want = {"control": control, "enable": ENABLE_OFF, "persist": 0x00}
        if back != want:
            raise SensorError(f"{self.MODEL}: read-back {back} differs from written {want}")
        return {
            "mode": "enable per sample (PON|AEN), power off after read",
            "gain": self.settings["gain"],
            "integration_ms": self.settings["integration_ms"],
            "rate_hz": self.settings["rate_hz"],
            "wait_s": round(self._wait_s, 6),
            "lux": "Adafruit alternate 1: (CH0-CH1)(1-CH1/CH0)/(ATIME*AGAIN/408)",
            "control": back["control"],
            "enable": back["enable"],
            "persist": back["persist"],
            "id": chip_id,
            "pid": self._rd(REG_PID),
            "status": self._rd(REG_STATUS),
        }

    def lux(self, ch0, ch1):
        if ch0 == 0:
            return 0.0
        cpl = self.settings["integration_ms"] * self.settings["gain"] / LUX_DF
        return (ch0 - ch1) * (1.0 - ch1 / ch0) / cpl

    def _saturated(self, ch0, ch1):
        # Both ADCs clip at SAT_100MS at 100 ms (datasheet p. 5, both channels): an IR-rich source
        # saturates CH1 first.
        return 0xFFFF in (ch0, ch1) or (self.settings["integration_ms"] == 100 and max(ch0, ch1) >= SAT_100MS)

    def measure(self, t_ns):
        try:
            self._wr(REG_CONFIG, self._again | self._atime)
            self._wr(REG_ENABLE, ENABLE_PON_AEN)
            t_start = self.clock.monotonic_ns()
            yield self._wait_s
            yield from wait_until(lambda: self._rd(REG_STATUS) & STATUS_AVALID, 0.005, 0.2, "TSL2591 AVALID")
            data = self.rd(CMD | REG_C0DATAL, 4)
        finally:
            self._wr(REG_ENABLE, ENABLE_OFF)
        ch0, ch1 = u16_le(data, 0), u16_le(data, 2)
        out = [Reading("full_counts", ch0, ch0, t_start), Reading("ir_counts", ch1, ch1, t_start)]
        if not self._saturated(ch0, ch1):
            out.append(Reading("lux", self.lux(ch0, ch1), None, t_start))
        return out

    def shutdown(self):
        self._wr(REG_ENABLE, ENABLE_OFF)
