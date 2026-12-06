"""Sensirion SGP40 VOC sensor (Adafruit 4829): the raw SRAW_VOC signal, humidity compensation fixed.

Source: Sensirion SGP40 datasheet, version 1.2 (February 2022): §4.2 address 0x59; §4.6 table 7 CRC-8
(poly 0x31, init 0xFF, no reflection, no final XOR; CRC(0xBE 0xEF) = 0x92); §4.7 table 8 commands
and execution times; table 9/10 measure_raw with the default compensation words 0x8000+0xA2 (50 %RH)
and 0x6666+0x93 (25 °C), SRAW_VOC is a big-endian u16 proportional to the log of the sensing
element's resistance; table 12/13 self test (0xD4xx pass, 0x4Bxx fail); table 14 heater off;
table 15/16 serial number (3 words); table 17 soft reset.

The soft reset is a general call (0x00 0x06) that resets every device on the bus segment, so it is
never used: configure() returns the chip to idle with the heater-off command instead. The VOC
index algorithm is Sensirion's host-side software and is not run here: only the raw ticks are
logged. The compensation words are constants, identical for both units by construction.

probe() sends heater-off first, so a unit left measuring by a crashed session still answers the
serial-number read.

Datasheet §3.1: "In case the Gas Index Algorithm is not used, discard the first measured value".
The logger keeps it; at analysis, drop the first sample after every config row.
"""

from ..driver import Driver, Reading, SensorError, crc8

ADDR = 0x59
CMD_MEASURE_RAW = b"\x26\x0F"
CMD_SELF_TEST = b"\x28\x0E"
CMD_HEATER_OFF = b"\x36\x15"
CMD_SERIAL = b"\x36\x82"

RH_WORD = b"\x80\x00\xA2"  # 50 %RH default, with its CRC (table 10)
T_WORD = b"\x66\x66\x93"  # 25 °C default, with its CRC (table 10)
MEASURE_CMD = CMD_MEASURE_RAW + RH_WORD + T_WORD

WAIT_MEASURE_S = 0.030  # max execution time, table 8
WAIT_SELF_TEST_S = 0.350  # max 320 ms
WAIT_FAST_S = 0.002  # max 1 ms (heater off, serial number)
SELF_TEST_PASS = 0xD4  # high byte of the result


class SGP40(Driver):
    MODEL = "SGP40"
    ADDRESSES = (ADDR,)
    DEFAULTS = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = 1.0  # the VOC algorithm assumes one measurement per second
        self.serial = None

    def words(self, data):
        """The 16-bit words of CRC-protected `data` (2 bytes + CRC each)."""
        out = []
        for i in range(0, len(data), 3):
            if crc8(data[i : i + 2]) != data[i + 2]:
                raise SensorError(f"SGP40 at 0x{self.address:02X}: CRC mismatch in {bytes(data).hex()}")
            out.append((data[i] << 8) | data[i + 1])
        return out

    def command(self, cmd, wait_s, n):
        """Write `cmd`, wait (configure/probe only), read `n` bytes."""
        self.bus.write(self.address, cmd)
        self.clock.sleep(wait_s)
        return self.bus.read(self.address, n)

    def read_serial(self):
        w = self.words(self.command(CMD_SERIAL, WAIT_FAST_S, 9))
        return "serial:" + "".join(f"{x:04x}" for x in w)

    def probe(self):
        try:
            self.bus.write(self.address, CMD_HEATER_OFF)  # a unit left measuring would not answer
            self.clock.sleep(WAIT_FAST_S)
            self.read_serial()
        except (OSError, SensorError):
            return False
        return True

    def configure(self):
        self.bus.write(self.address, CMD_HEATER_OFF)  # to idle; the general-call reset is off limits
        self.clock.sleep(WAIT_FAST_S)
        self.serial = self.read_serial()
        result = self.words(self.command(CMD_SELF_TEST, WAIT_SELF_TEST_S, 3))[0]
        return {
            "serial": self.serial,
            "self_test": result,
            "self_test_ok": (result >> 8) == SELF_TEST_PASS,
            "rh_word": RH_WORD.hex(),
            "t_word": T_WORD.hex(),
        }

    def identity(self):
        return self.serial

    def measure(self, t_ns):
        self.bus.write(self.address, MEASURE_CMD)
        t = yield WAIT_MEASURE_S
        (ticks,) = self.words(self.bus.read(self.address, 3))
        return [Reading("sraw_ticks", ticks, ticks, t)]

    def shutdown(self):
        self.bus.write(self.address, CMD_HEATER_OFF)
