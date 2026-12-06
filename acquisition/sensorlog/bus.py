"""I²C access for the drivers: one small interface, a real smbus2 back end, and the PCA9548.

Every driver talks to a `Bus` through three primitives (`write`, `read`, `write_read`, the last
with a repeated start) plus the register helpers built on them. The real back end issues each
primitive as one `I2C_RDWR` ioctl, so a register read is one transaction on the wire.

A `MuxedBus` is a `Bus` that selects its PCA9548 channel before every transaction. The mux
remembers the channel it last selected, so a run of transactions on one channel costs a single
select; after any bus error the scheduler calls `invalidate()`, because a failed transaction
leaves the mux state unknown.
"""


class BusOps:
    """Register helpers on top of the three primitives a back end implements:
    `write(addr, data)`, `read(addr, n) -> bytes` and `write_read(addr, data, n) -> bytes`."""

    def read_reg(self, addr, reg, n):
        return self.write_read(addr, bytes([reg]), n)

    def read_u8(self, addr, reg):
        return self.read_reg(addr, reg, 1)[0]

    def write_reg(self, addr, reg, data):
        if isinstance(data, int):
            data = bytes([data])
        self.write(addr, bytes([reg]) + bytes(data))

    def probe(self, addr):
        """True if a device acknowledges a one-byte read at `addr` (i2cdetect -r)."""
        try:
            self.read(addr, 1)
        except OSError:
            return False
        return True

    def invalidate(self):
        """Forget cached routing state after an error; plain buses have none."""


class SMBus2Bus(BusOps):
    """A Linux /dev/i2c-N bus through smbus2's I2C_RDWR."""

    def __init__(self, number):
        from smbus2 import SMBus, i2c_msg  # imported here so the package loads without smbus2

        self.number = number
        self._bus = SMBus(number)
        self._msg = i2c_msg

    def write(self, addr, data):
        self._bus.i2c_rdwr(self._msg.write(addr, bytes(data)))

    def read(self, addr, n):
        msg = self._msg.read(addr, n)
        self._bus.i2c_rdwr(msg)
        return bytes(list(msg))

    def write_read(self, addr, data, n):
        out = self._msg.write(addr, bytes(data))
        msg = self._msg.read(addr, n)
        self._bus.i2c_rdwr(out, msg)
        return bytes(list(msg))

    def close(self):
        self._bus.close()


class Mux:
    """A PCA9548 on `bus` at `addr`: one downstream channel enabled at a time."""

    def __init__(self, bus, addr=0x70):
        self.bus = bus
        self.addr = addr
        self.current = None

    def select(self, channel):
        if self.current != channel:
            self.current = None
            self.bus.write(self.addr, bytes([1 << channel]))
            self.current = channel

    def disable(self):
        self.current = None
        self.bus.write(self.addr, b"\x00")
        self.current = -1

    def control(self):
        """The control register as the chip reports it (bit n = channel n enabled)."""
        return self.bus.read(self.addr, 1)[0]

    def invalidate(self):
        self.current = None


class MuxedBus(BusOps):
    """The bus as seen from one mux channel."""

    def __init__(self, mux, channel):
        if not 0 <= channel <= 7:
            raise ValueError(f"PCA9548 channel {channel} out of range 0-7")
        self.mux = mux
        self.channel = channel

    def write(self, addr, data):
        self.mux.select(self.channel)
        self.mux.bus.write(addr, data)

    def read(self, addr, n):
        self.mux.select(self.channel)
        return self.mux.bus.read(addr, n)

    def write_read(self, addr, data, n):
        self.mux.select(self.channel)
        return self.mux.bus.write_read(addr, data, n)

    def invalidate(self):
        self.mux.invalidate()
