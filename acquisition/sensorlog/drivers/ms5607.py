"""TE MS5607 barometer (the "HW-291" boards), command protocol as in the pressure dataset's logger.

Command sequence ported from `acquisition/pressure_pi_loggers/MS5607_noise_log.py`: reset, PROM words
read big-endian, convert D1 then D2 at OSR 4096 with the same conservative waits, ADC read as
command 0x00 followed by a 3-byte read. Two things differ from that logger, on purpose:

- the second-order compensation uses the MS5607 constants (that logger applied the MS5611
  ones; `pressure_dataset/revalidation/ms5607_compensation_branch.py`), and the arithmetic is exact integer,
  truncating toward zero like the datasheet's int64 C, instead of going through floats;
- `formula = "MS5611"` switches the whole calculation to the MS5611 datasheet, for the
  bring-up check that settles which chip the HW-291 carries.

The raw D1/D2 are logged in `val` and the PROM in the config row, so either formula can be
re-applied offline; they are also written as `raw` rows (`raw_adc_press`,
`raw_adc_temp`), as in that logger;
`pressure_dataset/revalidation/ms5607_compensation_branch.py` reads them. Both sample rows carry
the cycle's time, as in that logger, because the loaders merge temperature and pressure
on an exact `ts`.

The chip has no ID register and shares 0x76/0x77 with the BMP280, so `probe()` and `configure()`
check the PROM's CRC-4 instead (`require_prom_crc`, default true); `check-ms56xx` turns the
requirement off, because it is the tool that diagnoses a bad PROM.
"""

from ..driver import Driver, Reading, SensorError, tdiv

CMD_RESET = 0x1E
CMD_ADC_READ = 0x00
CMD_PROM_READ = 0xA0
CMD_CONVERT_D1 = 0x40
CMD_CONVERT_D2 = 0x50

# OSR -> (command offset, wait in s); the waits are that logger's, above the datasheet maxima.
OSR = {256: (0x00, 0.002), 512: (0x02, 0.003), 1024: (0x04, 0.004), 2048: (0x06, 0.006), 4096: (0x08, 0.015)}


def crc4(prom):
    """The PROM CRC (TE AN520): over the eight words with the CRC nibble of word 7 zeroed."""
    words = list(prom)
    words[7] &= 0xFF00
    rem = 0
    for i in range(16):
        rem ^= (words[i >> 1] & 0x00FF) if i % 2 else (words[i >> 1] >> 8)
        for _ in range(8):
            rem = ((rem << 1) ^ 0x3000) if rem & 0x8000 else (rem << 1)
            rem &= 0xFFFF
    return (rem >> 12) & 0x000F


def compensate(d1, d2, c, formula="MS5607"):
    """Datasheet first- and second-order compensation: (TEMP in 0.01 °C, P in Pa), integers."""
    c1, c2, c3, c4, c5, c6 = c
    dt = d2 - c5 * 2**8
    temp = 2000 + tdiv(dt * c6, 2**23)
    if formula == "MS5607":
        off = c2 * 2**17 + tdiv(c4 * dt, 2**6)
        sens = c1 * 2**16 + tdiv(c3 * dt, 2**7)
    else:
        off = c2 * 2**16 + tdiv(c4 * dt, 2**7)
        sens = c1 * 2**15 + tdiv(c3 * dt, 2**8)
    t2 = off2 = sens2 = 0
    if temp < 2000:
        t2 = tdiv(dt * dt, 2**31)
        if formula == "MS5607":
            off2 = tdiv(61 * (temp - 2000) ** 2, 2**4)
            sens2 = 2 * (temp - 2000) ** 2
            if temp < -1500:
                off2 += 15 * (temp + 1500) ** 2
                sens2 += 8 * (temp + 1500) ** 2
        else:
            off2 = tdiv(5 * (temp - 2000) ** 2, 2)
            sens2 = tdiv(5 * (temp - 2000) ** 2, 4)
            if temp < -1500:
                off2 += 7 * (temp + 1500) ** 2
                sens2 += tdiv(11 * (temp + 1500) ** 2, 2)
    temp -= t2
    off -= off2
    sens -= sens2
    p = tdiv(tdiv(d1 * sens, 2**21) - off, 2**15)
    return temp, p


class MS5607(Driver):
    MODEL = "MS5607"
    ADDRESSES = (0x76, 0x77)
    DEFAULTS = {"rate_hz": 5.0, "osr": 4096, "formula": "MS5607", "require_prom_crc": True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = 1.0 / float(self.settings["rate_hz"])
        self.cmd_offset, self.wait_s = self.choice("osr", OSR)
        self.choice("formula", {"MS5607": 0, "MS5611": 1})
        self.prom = None

    def read_prom(self):
        return [int.from_bytes(self.bus.write_read(self.address, bytes([CMD_PROM_READ + 2 * i]), 2), "big") for i in range(8)]

    @staticmethod
    def prom_ok(prom):
        return crc4(prom) == prom[7] & 0x000F

    def probe(self):
        """A chip whose PROM carries a valid CRC-4 (a BMP280 at the same address answers the PROM
        commands with its own calibration bytes and fails this); with `require_prom_crc` off, any
        chip whose PROM is not blank."""
        try:
            prom = self.read_prom()
        except OSError:
            return False
        if all(w == 0 for w in prom) or all(w == 0xFFFF for w in prom):
            return False  # blank: an all-zero PROM would even carry a valid CRC (0)
        return self.prom_ok(prom) or not self.settings["require_prom_crc"]

    def configure(self):
        self.bus.write(self.address, bytes([CMD_RESET]))
        self.clock.sleep(0.010)
        prom = self.read_prom()
        if not self.prom_ok(prom):
            prom = self.read_prom()  # one re-read before calling it a property of the chip
        if all(w == 0 for w in prom) or all(w == 0xFFFF for w in prom):
            raise SensorError(f"MS5607 at 0x{self.address:02X}: PROM reads {prom[0]:#06x} everywhere")
        self.prom = prom
        if self.settings["require_prom_crc"] and not self.prom_ok(prom):
            raise SensorError(f"MS5607 at 0x{self.address:02X}: PROM CRC-4 mismatch, {[f'{w:04x}' for w in prom]}: "
                              "wrong chip at this address, or a bad PROM (check-ms56xx still reads it)")
        return {
            "osr": self.settings["osr"],
            "rate_hz": self.settings["rate_hz"],
            "formula": self.settings["formula"],
            "prom": prom,
            "prom_crc_ok": self.prom_ok(prom),
        }

    def identity(self):
        return "prom:" + "".join(f"{w:04x}" for w in self.prom)

    def calibration(self):
        return [(f"C{i}", self.prom[i]) for i in range(1, 7)]

    def read_adc(self, what):
        value = int.from_bytes(self.bus.write_read(self.address, bytes([CMD_ADC_READ]), 3), "big")
        if value == 0:
            raise SensorError(f"MS5607 at 0x{self.address:02X}: {what} conversion not finished")
        return value

    def measure(self, t_ns):
        self.bus.write(self.address, bytes([CMD_CONVERT_D1 + self.cmd_offset]))
        yield self.wait_s
        d1 = self.read_adc("D1")
        self.bus.write(self.address, bytes([CMD_CONVERT_D2 + self.cmd_offset]))
        yield self.wait_s
        d2 = self.read_adc("D2")
        temp, p = compensate(d1, d2, self.prom[1:7], self.settings["formula"])
        # One time for both rails (the D2 conversion starts ≈ `wait_s` later, deterministically):
        # the loaders inner-merge temperature and pressure on an exact `ts`.
        return [
            Reading("temperature_C", temp / 100.0, d2, t_ns),
            Reading("pressure_Pa", float(p), d1, t_ns),
            Reading("raw_adc_press", d1, d1, t_ns, "raw"),
            Reading("raw_adc_temp", d2, d2, t_ns, "raw"),
        ]
