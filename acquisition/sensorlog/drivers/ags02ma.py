"""ASAIR AGS02MA MEMS gas (TVOC) sensor, on its own slow software I²C bus.

From the ASAIR datasheet (June 2022, §3, table 2): address 0x1A, ≤ 30 kHz; a read is a write of
the register (STOP) followed by a separate 5-byte read (Data1–4 + CRC-8, poly 0x31, init 0xFF);
"instruction processing time" 1500 ms for data acquisition (0x00) and resistance (0x20), 30 ms for
the version (0x11); a read or write comes ≥ 30 ms after a write, and the acquisition command must
not be sent more often than every 1.5 s. Status byte bit 0 (RDY) is 0 when the data are valid, 1
while pre-heating (≥ 120 s). TVOC is in ppb, resistance in 0.1 kΩ. The resistance is the raw MOX
signal and the one worth fingerprinting; TVOC is the vendor's estimate from it.

What the unit does on the bench (version frame 18 09 13 01): a 5-byte read 30–150 ms after the register write returns
a valid frame; from 200 ms on, as a second read inside that window, or with no write before it, the
read returns `ff ff ac ff ff` (address ACKed, no data). So the datasheet's 1500 ms, which Adafruit's
driver also waits, is not a wait before the read on this firmware: a data read after that wait
fails every time. It is the sensor's own measurement cadence: asked every 2 s the values move from
cycle to cycle, asked every 0.5 s they froze for the whole 5 s (RDY stayed 0). Hence: register,
`read_after_s` (READ_AFTER_S by default), one read, for the resistance and then TVOC, scheduled every `period_s`
(2 s by default, never under MIN_PERIOD_S). The resistance is stamped with the cycle start, TVOC
with its own request. Whether a frame answers the previous request or the sensor's free-running
cycle the datasheet does not say; either way it is at most one cycle old. `read_tvoc = false`
makes the cycle one request and one
read, the resistance only: no TVOC estimate and no RDY bit (pre-heat) are logged then.

After a failed cycle: the first resistance of the next cycle reads ≈ 0.31 of
the unit's median, with a valid CRC — 46 of 46 on unit 2 in a 10-minute run and 1 of 1
on unit 1, none of the other 345 readings; the first reading after a configure is
normal. It follows a NAK at the cycle's first request (unit 2) as much as one on the TVOC read after
a resistance that was served (unit 1: 25 and 59 flagged cycles in two runs, at 0.26-0.32), so
it is not a missed request; what the failed transaction leaves in the module is unknown. The reading
stays in the file, and that cycle carries an extra
`Reading("after_error", 1, None, t, "burst")` (as the MSA311 flags a repeat): a loader drops that
cycle's resistance. A cycle counts as failed when `measure()` raised before it returned, so a
re-configure in between does not clear the flag.

Slot B runs one second after slot A (`INTERLEAVE`), to reduce the NAKs described below:
without it both units' cycles start at the same instant, so the two software buses bit-bang
together, on pins of one RP1 GPIO bank, with the full rig keeping the CPUs busy; in the one
10-minute run where bus 20 sat idle in back-off, unit 2 logged 300 of 300. With the offset
(one hour) unit 2's failures at the cycle's first request went from 50 and 9 in two earlier
10-minute runs to 1: consistent with the overlap mattering, one run, no control. The pair's
skew is ≈ 1 s by design, small against the module's own 2 s cadence.

Known limit: address NAKs (errno 6). With the mux buses at 100 kHz and 75 % busy and both software
buses at 20 kHz, both units fell into 20-40 s spells of NAKs under this cadence, 41 in 3 min, each
spell ended by a re-initialisation or on its own; with the mux buses at 400 kHz and bus 21 at 10 kHz
against bus 20 at 20 kHz there was one NAK in 5 min on unit 1 and none on unit 2, but the mux-bus
load and a reboot changed at the same time, so that is not a controlled comparison.
The spells overlapped in time on the two units, so something shared was the first
suspect: the datasheet names a supply under 3.0 V as a communication-failure cause, and the two heaters
sit at the far end of the rails — ruled out: VDD at the legs stays above 3.0 V under load. Loose female
jumpers on the 2.5 mm legs were the next suspicion, and mounting on a breadboard did not settle it:
on the gas breadboard, unit 1 at 20 kHz failed every cycle while the ENS160 and SGP40 logged
and none with any other group; with both software buses at 10 kHz it passed every gas test and a
10-minute full-rig run (300 of 300), while unit 2 lost 57 of 300 cycles in that run (42 register bytes
NAKed, errno 5, and 15 address NAKs, rising from 2 to 10 a minute) after none in the 45 s tests; in the
next run unit 1 lost 27 and unit 2 12. Each unit loses 0-19 % of its cycles, moving between the units
from run to run, and only with the full rig or the gas group running. The two fail at different
points: unit 2 at the cycle's first request, unit 1 only on the
second command of a cycle, the TVOC read at READ_AFTER_S and, at 80 ms, the TVOC request as well
(22 of 83 cycles), so the wait is not the cause. With `read_tvoc = false`, one request and one read a
cycle, both units logged 900 of 900 in 30 minutes on the full rig; the logger runs so
with its configuration file. Why unit 1 misses a second command only with the full rig running is open.
"""

from ..driver import Driver, Reading, SensorError, crc8

REG_TVOC = 0x00
REG_VERSION = 0x11
REG_RESISTANCE = 0x20
READ_AFTER_S = 0.040  # datasheet minimum 30 ms; the window closes between 150 and 200 ms (bench)
READ_WINDOW_S = (0.030, 0.150)  # where `read_after_s` may go: the datasheet minimum, the bench's last good read
WAIT_VERSION_S = 0.030
MIN_PERIOD_S = 1.6  # the sensor stops updating when asked more often than every 1.5 s (bench, datasheet note 3)


class AGS02MA(Driver):
    MODEL = "AGS02MA"
    ADDRESSES = (0x1A,)
    DEFAULTS = {"period_s": 2.0, "read_after_s": READ_AFTER_S, "read_tvoc": True}
    INTERLEAVE = True  # slot B half a period later: the two software buses never bit-bang at once

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = float(self.settings["period_s"])
        if self.period_s < MIN_PERIOD_S:
            raise ValueError(f"{self.MODEL}: period_s={self.period_s!r} under {MIN_PERIOD_S} s: the sensor stops updating when asked more often")
        self.read_after_s = float(self.settings["read_after_s"])
        if not READ_WINDOW_S[0] <= self.read_after_s <= READ_WINDOW_S[1]:
            raise ValueError(f"{self.MODEL}: read_after_s={self.read_after_s!r} outside {READ_WINDOW_S} s, where this firmware answers a read")
        self.read_tvoc = self.settings["read_tvoc"]
        if not isinstance(self.read_tvoc, bool):
            raise ValueError(f"{self.MODEL}: read_tvoc={self.read_tvoc!r} must be true or false")
        self.unfinished = False  # the last measure() raised before it returned: flag the next cycle

    def frame(self, data):
        if crc8(data[:4]) != data[4]:
            raise SensorError(f"AGS02MA at 0x{self.address:02X}: CRC mismatch in {bytes(data).hex()}")
        return data

    def request(self, reg):
        self.bus.write(self.address, bytes([reg]))

    def fetch(self):
        return self.frame(self.bus.read(self.address, 5))

    def version(self):
        """The four version bytes as hex (the bench unit reads 18 09 13 01: a date and a revision)."""
        self.request(REG_VERSION)
        self.clock.sleep(WAIT_VERSION_S)
        return bytes(self.fetch()[:4]).hex()

    def probe(self):
        try:
            self.version()
        except (OSError, SensorError):
            return False
        return True

    def configure(self):
        return {"version": self.version(), "read_after_s": self.read_after_s, "read_tvoc": self.read_tvoc, "period_s": self.period_s}

    def measure(self, t_ns):
        # Resistance first: it is the raw MOX signal the thesis wants. A failure anywhere in the cycle
        # raises and loses both readings, the resistance already read included (the scheduler takes
        # no partial result); the TVOC read is where unit 1 fails.
        after_error, self.unfinished = self.unfinished, True
        self.request(REG_RESISTANCE)
        t_tvoc = yield self.read_after_s
        r = self.fetch()
        res = int.from_bytes(r[:4], "big")
        out = [Reading("resistance_ohm", res * 100, res, t_ns)]
        if self.read_tvoc:
            self.request(REG_TVOC)
            yield self.read_after_s
            d = self.fetch()
            status = d[0]
            tvoc = (d[1] << 16) | (d[2] << 8) | d[3]
            out += [Reading("tvoc_ppb", tvoc, tvoc, t_tvoc), Reading("not_ready", status & 0x01, status, t_tvoc)]
        self.unfinished = False
        if after_error:
            out.append(Reading("after_error", 1, None, t_ns, "burst"))
        return out
