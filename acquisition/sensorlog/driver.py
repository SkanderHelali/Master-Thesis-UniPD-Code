"""The driver contract every sensor module implements, and the helpers they share.

A driver owns one chip at one address on one `Bus` (plain or behind a mux channel). The
scheduler calls:

- `__init__(bus, address, settings, clock)`: validate the settings and derive `period_s`; never
  touch the bus here (`config.py` builds every driver with `bus=None` to check a config file).
- `probe()` once: is the chip there and is it the right chip (ID register)? False, not an
  exception, when it is absent or wrong.
- `configure()` once, and again after repeated errors: reset and set the chip up, return a dict
  of the settings and of whatever registers were read back, for the session's `config` row.
  Blocking waits are allowed here (`self.clock.sleep`), nowhere else.
- `identity()` and `calibration()`, only after `configure()`.
- `measure(t_ns)` once per cycle: a **generator**. Each `yield s` hands the bus back to the
  scheduler for at least `s` seconds and receives the monotonic time at which it was resumed;
  the generator's return value is the list of `Reading`s. The delay counts from the *end* of the
  step that yielded it, so a conversion started in that step has had at least `s` when the
  generator resumes. Between two yields a driver does at most a few transactions, so one slow
  chip never blocks the others on its bus. A read that needs no wait may return the list
  directly instead of being a generator.
- `shutdown()` at the end of the session.

`period_s` is the time between the starts of two cycles; 0 means the driver paces itself with
its own yields (data-ready polling). A driver with `INTERLEAVE = True` (the emitters: ToF and
proximity) has slot B's cycles shifted by half a period, so the twin units never fire at the same
time; that needs `period_s > 0` and the emitter-on time inside half a period.
The AGS02MA uses it too, so its two software buses never bit-bang at the same instant (its docstring).
Both units of a model get the same settings by construction: settings are per model in the
config file, never per unit. `ADDRESSES` lists every address the chip can be strapped or
programmed to, default first; `config.py` refuses any other.

Each emitted sample is a distinct conversion: use the chip's data-ready flag, a host-triggered
one-shot mode, or its FIFO, never a timed read of a free-running register that can return the
same conversion twice. A FIFO drain gives sample i of n the time `t_read - (n-1-i) * odr_period`
and adds one `Reading("fifo_level", n, None, t_read, "burst")`; that fill-count series is the
chip's oscillator, itself a candidate fingerprint.

Rails (shared names, so files of different models agree): `temperature_C` for any die
thermometer, `accel_{x,y,z}_g`, `mag_{x,y,z}_uT`, `lux`, `als_counts`, `white_counts`,
`ir_counts`, `full_counts`, `uvs_counts`, `prox_counts`, `range_mm`, `tvoc_ppb`, `eco2_ppm`,
`aqi`, `resistance_ohm`, `sraw_ticks`, `pressure_Pa`. The physical value goes in `value`, the
chip's integer in `raw`; a value computed from two raw channels is logged next to those channels
as their own rails, with `raw=None`.
"""

from typing import NamedTuple, Optional

from .clock import Clock


class SensorError(Exception):
    """The chip answered, but not as its datasheet says (wrong ID, bad CRC, never ready)."""


class Reading(NamedTuple):
    rail: str  # channel and unit, e.g. "pressure_Pa"
    value: object  # physical value -> the `measurement` column
    raw: Optional[int] = None  # the integer the chip delivered -> the `val` column
    t_ns: Optional[int] = None  # acquisition time (monotonic ns); None = when it was read
    event: str = "sample"


class Driver:
    MODEL = ""  # as in the config file
    ADDRESSES = ()  # every address the chip can be strapped to, default first (for `scan`)
    ALIASES = ()  # addresses the chip also acknowledges, never strapped (TSL2591 0x28): hidden from scan's "unexpected", never offered as a fix
    DEFAULTS = {}  # every setting the config may override, with its default
    INTERLEAVE = False  # True: slot B runs half a period after slot A

    def __init__(self, bus, address, settings=None, clock=None):
        settings = dict(settings or {})
        unknown = sorted(set(settings) - set(self.DEFAULTS))
        if unknown:
            raise ValueError(f"{self.MODEL}: unknown setting(s) {unknown}; known: {sorted(self.DEFAULTS)}")
        self.bus = bus
        self.address = address
        self.settings = {**self.DEFAULTS, **settings}
        self.clock = clock or Clock()
        self.period_s = 0.0

    # Register shortcuts for this chip.
    def rd(self, reg, n=1):
        return self.bus.read_reg(self.address, reg, n)

    def rd8(self, reg):
        return self.bus.read_u8(self.address, reg)

    def wr(self, reg, data):
        self.bus.write_reg(self.address, reg, data)

    def choice(self, name, table):
        """The register value for setting `name`, which must be one of `table`'s keys."""
        value = self.settings[name]
        if value not in table:
            raise ValueError(f"{self.MODEL}: {name}={value!r} not in {sorted(table)}")
        return table[value]

    def probe(self):
        return self.bus.probe(self.address)

    def configure(self):
        raise NotImplementedError(f"{type(self).__name__}.configure")

    def identity(self):
        """A unique, readable chip identifier (serial number, factory trim) or None."""
        return None

    def calibration(self):
        """Factory coefficients as (name, value) pairs, logged as `calibration` rows."""
        return []

    def measure(self, t_ns):
        raise NotImplementedError(f"{type(self).__name__}.measure")

    def shutdown(self):
        """Leave the chip idle at the end of a session; default: nothing to do."""


def measure_blocking(driver):
    """One `measure()` cycle outside the scheduler, sleeping through its waits (bench tools)."""
    clock = driver.clock
    result = driver.measure(clock.monotonic_ns())
    if isinstance(result, list):
        return result
    try:
        delay = next(result)
        while True:
            clock.sleep(delay)
            delay = result.send(clock.monotonic_ns())
    except StopIteration as done:
        return done.value


def wait_until(ready, interval_s, timeout_s, what="data ready"):
    """Generator helper: `yield from wait_until(...)` polls `ready()` every `interval_s`.

    Counts the intervals rather than reading a clock, so a test drives it deterministically.
    """
    waited = 0.0
    while not ready():
        if waited >= timeout_s:
            raise SensorError(f"{what}: not after {timeout_s:g} s")
        yield interval_s
        waited += interval_s


def signed(value, bits):
    """Two's complement of an unsigned `bits`-wide integer."""
    if value & (1 << (bits - 1)):
        value -= 1 << bits
    return value


def tdiv(a, b):
    """Integer division truncating toward zero, as C's `/` on signed integers."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def u16_le(data, i=0):
    return data[i] | (data[i + 1] << 8)


def u16_be(data, i=0):
    return (data[i] << 8) | data[i + 1]


def crc8(data, poly=0x31, init=0xFF):
    """CRC-8, MSB first, no reflection, no final XOR (Sensirion's and ASAIR's word CRC)."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc
