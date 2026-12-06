"""ScioSense ENS160 MOX gas sensor (Adafruit 5606), STANDARD mode, raw hot-plate resistances logged.

Source: ENS160 Datasheet Version 1.3, SC-001224-DS-9, 2023-03-29: §16 (register map, table 16),
§16.2.2 OPMODE, §16.2.4 COMMAND, §16.2.5/16.2.6 TEMP_IN/RH_IN encodings, §16.2.7 DEVICE_STATUS,
§16.2.16 GPR_READ, §7 table 8 (raw resistance signals and Rires = 2^(Rraw/2048) in ohm), §11
table 10 (validity flag); I²C address: MISO/ADDR low 0x52, high 0x53 (§14). The datasheet gives no
reset or command execution times; 100 ms after RESET and 20 ms after a COMMAND follow the Adafruit
CircuitPython library (10 ms there) with margin. The Adafruit library also supplied the order
"idle -> CLRGPR -> compensation -> STANDARD" and the 2^(x/2048) conversion for all four GPR words.

Per cycle (STANDARD mode updates once per second): wait 0.9 s, then poll DEVICE_STATUS every 50 ms. The
two data blocks have their own flags: NEWDAT (bit 1) is cleared by the first DATA_x read and NEWGPR
(bit 0) by the first GPR_READx read, and the two need not rise at the same poll. So each is consumed
exactly once per cycle, at the poll where it is seen: DATA_AQI..DATA_ECO2 (0x21..0x25) when NEWDAT is
set, GPR_READ0..7 (0x48..0x4F) when NEWGPR is set, each stamped with the time of that poll; the cycle ends
when both have been read. If one has not appeared after the timeout, what was read is emitted; only
neither appearing is a SensorError. `validity` and `device_status` come from the status byte at which
DATA was read.

The four GPR words are the raw hot-plate values R1..R4 (HP0..HP3). The datasheet documents only R1
(GPR_READ[0:1]) and R4 (GPR_READ[6:7]); GPR_READ[2:5] as HP1/HP2 is backed by ScioSense's own driver, whose
measureRaw() fills _hp1_rs and _hp2_rs from them. The raw register is in arbitrary logarithmic units and
is converted by Rires = 2^(raw/2048) ohm (§7). Every `raw` is the register integer, so the ohm conversion
can be redone offline. The chip has no die thermometer. CONFIG, TEMP_IN and RH_IN are read back after being
written and compared; a mismatch is a SensorError.
"""

from ..driver import Driver, Reading, SensorError, u16_le

PART_ID = 0x00
OPMODE = 0x10
CONFIG = 0x11
COMMAND = 0x12
TEMP_IN = 0x13
RH_IN = 0x15
DEVICE_STATUS = 0x20
DATA_AQI = 0x21  # AQI (1 byte), TVOC (2, ppb), eCO2 (2, ppm): 0x21..0x25
GPR_READ = 0x48  # 8 bytes: HP0..HP3 raw words, little endian

CHIP_ID = 0x0160
MODE_IDLE = 0x01
MODE_STANDARD = 0x02
MODE_RESET = 0xF0
CMD_NOP = 0x00
CMD_GET_APPVER = 0x0E
CMD_CLRGPR = 0xCC
CONFIG_INT_OFF = 0x00  # INTn disabled, polling only

ST_STATAS = 0x80
ST_STATER = 0x40
ST_VALIDITY_SHIFT = 2
ST_VALIDITY_MASK = 0x03
ST_NEWDAT = 0x02
ST_NEWGPR = 0x01

RESET_S = 0.100
COMMAND_S = 0.020
MODE_S = 0.010  # after an OPMODE write; the datasheet gives no figure, ScioSense's library waits 10 ms
WAIT_S = 0.9  # standard mode delivers 1 sample/s; phase-locked to the previous NEWDAT read
POLL_S = 0.050
POLL_LIMIT = 100  # 5 s of polling after the 0.9 s wait


def temp_in_word(temp_c):
    """TEMP_IN = (T[°C] + 273.15) * 64 (datasheet §16.2.5: 25 °C -> 0x4A8A)."""
    return round((temp_c + 273.15) * 64)


def rh_in_word(rh_pct):
    """RH_IN = %RH * 512 (datasheet §16.2.6: 50 % -> 0x6400)."""
    return round(rh_pct * 512)


class ENS160(Driver):
    MODEL = "ENS160"
    ADDRESSES = (0x53, 0x52)
    DEFAULTS = {"temp_c": 25.0, "rh_pct": 50.0}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        t, rh = self.settings["temp_c"], self.settings["rh_pct"]
        if not -40.0 <= t <= 85.0:
            raise ValueError(f"{self.MODEL}: temp_c={t!r} outside -40..85")
        if not 0.0 <= rh <= 100.0:
            raise ValueError(f"{self.MODEL}: rh_pct={rh!r} outside 0..100")
        self.period_s = 0.0  # paced by the 1 Hz NEWDAT flag
        self.temp_word = temp_in_word(t)
        self.rh_word = rh_in_word(rh)

    def part_id(self):
        return u16_le(self.rd(PART_ID, 2))

    def probe(self):
        try:
            return self.part_id() == CHIP_ID
        except OSError:
            return False

    def command(self, cmd):
        self.wr(COMMAND, CMD_NOP)  # the command is taken on a change of the register
        self.wr(COMMAND, cmd)
        self.clock.sleep(COMMAND_S)
        self.wr(COMMAND, CMD_NOP)

    def configure(self):
        self.wr(OPMODE, MODE_RESET)
        self.clock.sleep(RESET_S)
        self.wr(OPMODE, MODE_IDLE)  # commands are only actioned in IDLE
        self.clock.sleep(MODE_S)
        part = self.part_id()
        if part != CHIP_ID:
            raise SensorError(f"ENS160 at 0x{self.address:02X}: PART_ID 0x{part:04X}, expected 0x{CHIP_ID:04X}")
        self.wr(CONFIG, CONFIG_INT_OFF)
        self.command(CMD_GET_APPVER)
        g = self.rd(GPR_READ, 8)
        version = f"{g[4]}.{g[5]}.{g[6]}"
        self.command(CMD_CLRGPR)
        self.rd(GPR_READ, 8)  # consume a NEWGPR the clear may raise, so the first cycle never logs the zeros
        self.wr(TEMP_IN, self.temp_word.to_bytes(2, "little"))  # LSB first: latched on the MSB write
        self.wr(RH_IN, self.rh_word.to_bytes(2, "little"))
        config_rb = self.rd8(CONFIG)
        temp_rb = u16_le(self.rd(TEMP_IN, 2))
        rh_rb = u16_le(self.rd(RH_IN, 2))
        if (config_rb, temp_rb, rh_rb) != (CONFIG_INT_OFF, self.temp_word, self.rh_word):
            raise SensorError(f"ENS160 at 0x{self.address:02X}: read-back CONFIG 0x{config_rb:02X}, TEMP_IN 0x{temp_rb:04X}, "
                              f"RH_IN 0x{rh_rb:04X} differ from what was written")
        self.wr(OPMODE, MODE_STANDARD)
        self.clock.sleep(MODE_S)
        opmode = self.rd8(OPMODE)
        if opmode != MODE_STANDARD:
            raise SensorError(f"ENS160 at 0x{self.address:02X}: OPMODE reads 0x{opmode:02X} after STANDARD was set")
        return {
            "part_id": part,
            "fw_version": version,
            "opmode": opmode,
            "config": config_rb,
            "temp_c": self.settings["temp_c"],
            "rh_pct": self.settings["rh_pct"],
            "temp_in": temp_rb,
            "rh_in": rh_rb,
            "status": self.rd8(DEVICE_STATUS),
        }

    def measure(self, t_ns):
        yield WAIT_S
        data = gpr = status_data = t_data = t_gpr = None
        polls = 0
        while True:
            status = self.rd8(DEVICE_STATUS)
            t = self.clock.monotonic_ns()
            if data is None and status & ST_NEWDAT:
                data, status_data, t_data = self.rd(DATA_AQI, 5), status, t
            if gpr is None and status & ST_NEWGPR:
                gpr, t_gpr = self.rd(GPR_READ, 8), t
            if data is not None and gpr is not None:
                break
            if polls >= POLL_LIMIT:
                if data is None and gpr is None:
                    raise SensorError(f"ENS160 at 0x{self.address:02X}: no NEWDAT or NEWGPR, DEVICE_STATUS=0x{status:02X}")
                break
            polls += 1
            yield POLL_S
        out = []
        if data is not None:
            validity = (status_data >> ST_VALIDITY_SHIFT) & ST_VALIDITY_MASK
            out += [
                Reading("aqi", data[0] & 0x07, data[0], t_data),
                Reading("tvoc_ppb", u16_le(data, 1), u16_le(data, 1), t_data),
                Reading("eco2_ppm", u16_le(data, 3), u16_le(data, 3), t_data),
                Reading("validity", validity, validity, t_data),
                Reading("device_status", status_data, status_data, t_data),
            ]
        if gpr is not None:
            for i in range(4):
                raw = u16_le(gpr, 2 * i)
                out.append(Reading(f"resistance_hp{i}_ohm", 2.0 ** (raw / 2048.0), raw, t_gpr))
        return out

    def shutdown(self):
        self.wr(OPMODE, MODE_IDLE)
