# SPDX-FileCopyrightText: 2017 Tony DiCola for Adafruit Industries
#
# SPDX-License-Identifier: MIT

"""ST VL53L0X time-of-flight ranging sensor (Adafruit 3317), single-shot mode.

ATTRIBUTION AND LICENCE
-----------------------
`configure()` and the helpers below it are a port of Adafruit_CircuitPython_VL53L0X
(`adafruit_vl53l0x.py`, fetched from the `main` branch on 2026-10-12), which is itself an
adaptation of Pololu's Arduino library (https://github.com/pololu/vl53l0x-arduino), which in turn
follows ST's VL53L0X API. Ported to the sensorlog phased API: the register writes, their values
and their order are the library's constructor, unchanged; only the I2C plumbing (`self.wr`,
`self.rd8`), the waits (`self.clock.sleep` with a finite timeout instead of a busy loop) and the
integer arithmetic (ints instead of floats, same results) differ.

    The MIT License (MIT)
    Copyright (c) 2017 Tony DiCola for Adafruit Industries

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software
    and associated documentation files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions: the above copyright
    notice and this permission notice shall be included in all copies or substantial portions of
    the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
    PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
    LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

    Pololu's VL53L0X library is under the same terms (Copyright (c) Pololu Corporation).

The ST datasheet (DS11555) does not document the register map; the tuning blob is ST's
opaque API content as carried by the two libraries above. Not verifiable without hardware.

Deviations from the library, all deliberate and listed:
- A soft reset (ST API VL53L0X_ResetDevice: SOFT_RESET_GO2_SOFT_RESET_N 0xBF = 0, wait for the
  model-ID register to read 0, then = 1, wait for it to read non-zero) comes first, because the
  driver contract wants a known state. The library never resets. Bench, both
  units: while held, the chip ACKs and 0xC0 reads 0x00; the release write ACKs at once; the chip
  then NAKs every read for about 1.5 ms before 0xC0 reads 0xEE again. So the boot wait treats a NAK
  as "not yet" (ST's loop ignores the read status too); without that, both units were lost to it.
- The measurement-timing budget the library restores after its first read-back is replaced with
  the configured one (33 ms by default). The library's own end state is the chip default.
- Every library sequence that changes register bank 0xFF ends with (0xFF,0x01), (0x00,0x01),
  (0xFF,0x00), (0x80,0x00). A session stop or bus error inside such a sequence leaves the chip on
  bank 1 with 0x80 = 1, so `_soft_reset()` (and `shutdown()`) first writes exactly that tail,
  and `_soft_reset()` always releases 0xBF back to 1 (a failed "reset took hold" wait must not
  leave the chip held in reset).
- Like the library (and unlike Pololu's default) the "2V8 I/O" bit (0x89 |= 1) is not set.
- The library's `io_timeout_s` defaults to 0 = wait forever; here every wait has a timeout.

Ranging: `measure()` is the library's `range` property, split into phases. Per cycle: the
stop-variable dance (register 0x91 restored from the value `configure()` read), SYSRANGE_START
0x00 = 0x01, wait for that bit to clear, poll RESULT_INTERRUPT_STATUS (0x13) & 0x07, read the 12
result bytes at RESULT_RANGE_STATUS (0x14; range mm is the big-endian word at +10, as in the
library; the status byte is byte 0 of the same read so both belong to one conversion), clear the
interrupt (SYSTEM_INTERRUPT_CLEAR 0x0B = 0x01). Both readings are stamped with the time the
scheduler resumed the generator just before the second half of the dance, i.e. immediately
before SYSRANGE_START is written (the laser fires then), not with the cycle start `t_ns`. Rails: `range_mm` (raw = the 16-bit word) and
`range_status` (raw = the whole status byte, value = bits 6:3, the ST DeviceRangeStatus code, 11
= valid (seen on the bench: 11 with a hand at 643–892 mm, 4, 6 or 9 with 8190/8191 mm on the
empty bench), so the filter-later rule is: keep rows with raw >> 3 & 0xF == 11). 8190/8191 mm in
`range_mm` is "nothing in range".

Emitter timing (INTERLEAVE = True): the laser only fires during a ranging that
we start, i.e. within the measurement timing budget after the SYSRANGE_START write. Worst case
emitter-on window = budget (33 ms) + scheduler lateness of slot A's start. Slot B starts half a
period (50 ms at 0.1 s) after slot A, so the window fits with 17 ms of slack; `__init__` refuses
a budget that is not shorter than half the period, and the stop-variable writes of slot B (about
3 ms of bus time) happen before its laser fires, which only adds margin. Assumed: that the
budget bounds the on-time (ST UM2039 says the budget is the total measurement time).

Bus cost per cycle at 10 Hz: 8 writes (2 bytes + address) for the dance, 1 start write, about 8
start-bit polls and 8 status polls (1-byte write-read), 1 12-byte read, 1 clear write: about 27
transactions, roughly 8 ms of bus time at 100 kHz, 270 transactions/s.
"""

from ..driver import Driver, Reading, SensorError, wait_until

# Register map (names as in the Adafruit library).
SYSRANGE_START = 0x00
SYSTEM_SEQUENCE_CONFIG = 0x01
SYSTEM_INTERRUPT_CONFIG_GPIO = 0x0A
SYSTEM_INTERRUPT_CLEAR = 0x0B
GPIO_HV_MUX_ACTIVE_HIGH = 0x84
RESULT_INTERRUPT_STATUS = 0x13
RESULT_RANGE_STATUS = 0x14
MSRC_CONFIG_CONTROL = 0x60
FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT = 0x44
PRE_RANGE_CONFIG_VCSEL_PERIOD = 0x50
PRE_RANGE_CONFIG_TIMEOUT_MACROP_HI = 0x51
MSRC_CONFIG_TIMEOUT_MACROP = 0x46
FINAL_RANGE_CONFIG_VCSEL_PERIOD = 0x70
FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI = 0x71
SOFT_RESET_GO2_SOFT_RESET_N = 0xBF
IDENTIFICATION_MODEL_ID = 0xC0
GLOBAL_CONFIG_SPAD_ENABLES_REF_0 = 0xB0
GLOBAL_CONFIG_REF_EN_START_SELECT = 0xB6
DYNAMIC_SPAD_NUM_REQUESTED_REF_SPAD = 0x4E
DYNAMIC_SPAD_REF_EN_START_OFFSET = 0x4F

# Tail of every library sequence that touches the 0xFF bank selector: back to bank 0, 0x80 = 0.
BANK0_TAIL = ((0xFF, 0x01), (0x00, 0x01), (0xFF, 0x00), (0x80, 0x00))

ID_BYTES = bytes([0xEE, 0xAA, 0x10])  # registers 0xC0..0xC2, library constructor ("section 3.2")
IO_TIMEOUT_S = 0.5  # assumed value: the library has none (0 = forever); ranging takes ~33 ms
POLL_S = 0.001  # configure() poll step
CYCLE_POLL_S = 0.003  # measure() poll step
SIGNAL_RATE_LIMIT = 0.25  # MCPS, library constructor
BUDGETS_US = {20: 20000, 25: 25000, 33: 33000, 40: 40000, 50: 50000, 66: 66000, 100: 100000}


def decode_timeout(val):
    """Library `_decode_timeout`: (LSByte * 2^MSByte) + 1, in integers."""
    return (val & 0xFF) * (1 << ((val & 0xFF00) >> 8)) + 1


def encode_timeout(timeout_mclks):
    """Library `_encode_timeout`."""
    timeout_mclks = int(timeout_mclks) & 0xFFFF
    ls_byte = 0
    ms_byte = 0
    if timeout_mclks > 0:
        ls_byte = timeout_mclks - 1
        while ls_byte > 255:
            ls_byte >>= 1
            ms_byte += 1
        return ((ms_byte << 8) | (ls_byte & 0xFF)) & 0xFFFF
    return 0


def timeout_mclks_to_us(timeout_period_mclks, vcsel_period_pclks):
    macro_period_ns = ((2304 * vcsel_period_pclks * 1655) + 500) // 1000
    return ((timeout_period_mclks * macro_period_ns) + (macro_period_ns // 2)) // 1000


def timeout_us_to_mclks(timeout_period_us, vcsel_period_pclks):
    macro_period_ns = ((2304 * vcsel_period_pclks * 1655) + 500) // 1000
    return ((timeout_period_us * 1000) + (macro_period_ns // 2)) // macro_period_ns


class VL53L0X(Driver):
    MODEL = "VL53L0X"
    ADDRESSES = (0x29,)  # programmable in hardware, but this driver never changes it
    DEFAULTS = {"budget_ms": 33, "period_s": 0.1}
    INTERLEAVE = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget_us = self.choice("budget_ms", BUDGETS_US)
        self.period_s = float(self.settings["period_s"])
        if self.period_s <= 0:
            raise ValueError(f"{self.MODEL}: period_s={self.period_s!r} must be > 0")
        if self.budget_us >= self.period_s * 1e6 / 2:
            raise ValueError(
                f"{self.MODEL}: budget_ms={self.settings['budget_ms']} does not fit in half of "
                f"period_s={self.period_s:g} (the twin units must not overlap)"
            )
        self.stop_variable = None

    def probe(self):
        try:
            return self.rd(IDENTIFICATION_MODEL_ID, 3) == ID_BYTES
        except OSError:
            return False

    # Helpers ported from the library

    def _wr_pairs(self, pairs):
        for reg, val in pairs:
            self.wr(reg, val)

    def _rd16(self, reg):
        return int.from_bytes(self.rd(reg, 2), "big")

    def _wr16(self, reg, val):
        self.wr(reg, bytes([(val >> 8) & 0xFF, val & 0xFF]))

    def _wait(self, ready, what):
        """Block with `clock.sleep` until `ready()`, at most IO_TIMEOUT_S (configure() only)."""
        start = self.clock.monotonic_ns()
        while not ready():
            if (self.clock.monotonic_ns() - start) / 1e9 >= IO_TIMEOUT_S:
                raise SensorError(f"{self.MODEL}: timeout waiting for {what}")
            self.clock.sleep(POLL_S)

    def _rd8_or_none(self, reg):
        """`rd8`, or None when the chip does not acknowledge (it does not for ~1.5 ms after a reset)."""
        try:
            return self.rd8(reg)
        except OSError:
            return None

    def _soft_reset(self):
        # ST API VL53L0X_ResetDevice; the library does not do this.
        self._wr_pairs(BANK0_TAIL)  # a crashed session may have left bank 1 / 0x80 = 1
        self.wr(SOFT_RESET_GO2_SOFT_RESET_N, 0x00)
        try:
            self._wait(lambda: self.rd8(IDENTIFICATION_MODEL_ID) == 0x00, "reset to take hold")
            self.clock.sleep(0.002)
        finally:
            self.wr(SOFT_RESET_GO2_SOFT_RESET_N, 0x01)  # never leave the chip held in reset
        self._wait(lambda: self._rd8_or_none(IDENTIFICATION_MODEL_ID) not in (None, 0x00), "boot after reset")

    def _get_spad_info(self):
        # Library `_get_spad_info` (Pololu getSpadInfo): reference SPAD count and type.
        self._wr_pairs(((0x80, 0x01), (0xFF, 0x01), (0x00, 0x00), (0xFF, 0x06)))
        self.wr(0x83, self.rd8(0x83) | 0x04)
        self._wr_pairs(((0xFF, 0x07), (0x81, 0x01), (0x80, 0x01), (0x94, 0x6B), (0x83, 0x00)))
        self._wait(lambda: self.rd8(0x83) != 0x00, "SPAD info")
        self.wr(0x83, 0x01)
        tmp = self.rd8(0x92)
        count = tmp & 0x7F
        is_aperture = ((tmp >> 7) & 0x01) == 1
        self._wr_pairs(((0x81, 0x00), (0xFF, 0x06)))
        self.wr(0x83, self.rd8(0x83) & ~0x04 & 0xFF)
        self._wr_pairs(((0xFF, 0x01), (0x00, 0x01), (0xFF, 0x00), (0x80, 0x00)))
        return count, is_aperture

    def _perform_single_ref_calibration(self, vhv_init_byte):
        # Library `_perform_single_ref_calibration` (ST VL53L0X_perform_single_ref_calibration).
        self.wr(SYSRANGE_START, 0x01 | vhv_init_byte & 0xFF)
        self._wait(lambda: self.rd8(RESULT_INTERRUPT_STATUS) & 0x07 != 0, "reference calibration")
        self.wr(SYSTEM_INTERRUPT_CLEAR, 0x01)
        self.wr(SYSRANGE_START, 0x00)

    def _get_vcsel_pulse_period(self, reg):
        return ((self.rd8(reg) + 1) & 0xFF) << 1

    def _get_sequence_step_enables(self):
        sequence_config = self.rd8(SYSTEM_SEQUENCE_CONFIG)
        tcc = (sequence_config >> 4) & 0x1 > 0
        dss = (sequence_config >> 3) & 0x1 > 0
        msrc = (sequence_config >> 2) & 0x1 > 0
        pre_range = (sequence_config >> 6) & 0x1 > 0
        final_range = (sequence_config >> 7) & 0x1 > 0
        return tcc, dss, msrc, pre_range, final_range

    def _get_sequence_step_timeouts(self, pre_range):
        pre_vcsel = self._get_vcsel_pulse_period(PRE_RANGE_CONFIG_VCSEL_PERIOD)
        msrc_dss_tcc_mclks = (self.rd8(MSRC_CONFIG_TIMEOUT_MACROP) + 1) & 0xFF
        msrc_dss_tcc_us = timeout_mclks_to_us(msrc_dss_tcc_mclks, pre_vcsel)
        pre_range_mclks = decode_timeout(self._rd16(PRE_RANGE_CONFIG_TIMEOUT_MACROP_HI))
        pre_range_us = timeout_mclks_to_us(pre_range_mclks, pre_vcsel)
        final_vcsel = self._get_vcsel_pulse_period(FINAL_RANGE_CONFIG_VCSEL_PERIOD)
        final_range_mclks = decode_timeout(self._rd16(FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI))
        if pre_range:
            final_range_mclks -= pre_range_mclks
        final_range_us = timeout_mclks_to_us(final_range_mclks, final_vcsel)
        return msrc_dss_tcc_us, pre_range_us, final_range_us, final_vcsel, pre_range_mclks

    def get_measurement_timing_budget(self):
        """Library `measurement_timing_budget` getter, microseconds."""
        budget_us = 1910 + 960  # start overhead + end overhead
        tcc, dss, msrc, pre_range, final_range = self._get_sequence_step_enables()
        msrc_dss_tcc_us, pre_range_us, final_range_us, _, _ = self._get_sequence_step_timeouts(pre_range)
        if tcc:
            budget_us += msrc_dss_tcc_us + 590
        if dss:
            budget_us += 2 * (msrc_dss_tcc_us + 690)
        elif msrc:
            budget_us += msrc_dss_tcc_us + 660
        if pre_range:
            budget_us += pre_range_us + 660
        if final_range:
            budget_us += final_range_us + 550
        return budget_us

    def set_measurement_timing_budget(self, budget_us):
        """Library `measurement_timing_budget` setter (ValueError -> SensorError, see below)."""
        used_budget_us = 1320 + 960  # start (differs from the getter) + end overhead
        tcc, dss, msrc, pre_range, final_range = self._get_sequence_step_enables()
        timeouts = self._get_sequence_step_timeouts(pre_range)
        msrc_dss_tcc_us, pre_range_us = timeouts[0], timeouts[1]
        final_vcsel, pre_range_mclks = timeouts[3], timeouts[4]
        if tcc:
            used_budget_us += msrc_dss_tcc_us + 590
        if dss:
            used_budget_us += 2 * (msrc_dss_tcc_us + 690)
        elif msrc:
            used_budget_us += msrc_dss_tcc_us + 660
        if pre_range:
            used_budget_us += pre_range_us + 660
        if final_range:
            used_budget_us += 550
            # The final-range timeout is what remains of the budget after every other step.
            if used_budget_us > budget_us:
                raise SensorError(f"{self.MODEL}: requested timing budget {budget_us} us is too small")
            final_range_timeout_us = budget_us - used_budget_us
            final_range_timeout_mclks = timeout_us_to_mclks(final_range_timeout_us, final_vcsel)
            if pre_range:
                final_range_timeout_mclks += pre_range_mclks
            self._wr16(FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI, encode_timeout(final_range_timeout_mclks))

    def _stop_variable_dance(self, last):
        """The library's `do_range_measurement` writes, split over two bus steps."""
        pairs = (
            (0x80, 0x01),
            (0xFF, 0x01),
            (0x00, 0x00),
            (0x91, self.stop_variable),
            (0x00, 0x01),
            (0xFF, 0x00),
            (0x80, 0x00),
            (SYSRANGE_START, 0x01),
        )
        self._wr_pairs(pairs[4:] if last else pairs[:4])

    # Driver contract

    def configure(self):
        self._soft_reset()
        ident = self.rd(IDENTIFICATION_MODEL_ID, 3)
        if ident != ID_BYTES:
            raise SensorError(f"{self.MODEL}: ID registers 0xC0..0xC2 read {ident.hex()}, expected {ID_BYTES.hex()}")
        # Set I2C standard mode.
        self._wr_pairs(((0x88, 0x00), (0x80, 0x01), (0xFF, 0x01), (0x00, 0x00)))
        self.stop_variable = self.rd8(0x91)
        self._wr_pairs(((0x00, 0x01), (0xFF, 0x00), (0x80, 0x00)))
        # Disable SIGNAL_RATE_MSRC (bit 1) and SIGNAL_RATE_PRE_RANGE (bit 4) limit checks.
        self.wr(MSRC_CONFIG_CONTROL, self.rd8(MSRC_CONFIG_CONTROL) | 0x12)
        # Final-range signal rate limit 0.25 MCPS, 9.7 fixed point.
        self._wr16(FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT, int(SIGNAL_RATE_LIMIT * (1 << 7)))
        self.wr(SYSTEM_SEQUENCE_CONFIG, 0xFF)
        spad_count, spad_is_aperture = self._get_spad_info()
        # RefGoodSpadMap: read from GLOBAL_CONFIG_SPAD_ENABLES_REF_0.._5.
        ref_spad_map = bytearray(self.rd(GLOBAL_CONFIG_SPAD_ENABLES_REF_0, 6))
        good_spad_map = bytes(ref_spad_map)
        self._wr_pairs(
            (
                (0xFF, 0x01),
                (DYNAMIC_SPAD_REF_EN_START_OFFSET, 0x00),
                (DYNAMIC_SPAD_NUM_REQUESTED_REF_SPAD, 0x2C),
                (0xFF, 0x00),
                (GLOBAL_CONFIG_REF_EN_START_SELECT, 0xB4),
            )
        )
        first_spad_to_enable = 12 if spad_is_aperture else 0
        spads_enabled = 0
        for i in range(48):
            if i < first_spad_to_enable or spads_enabled == spad_count:
                # Below the first SPAD to enable, or enough already enabled: clear this bit.
                ref_spad_map[i // 8] &= ~(1 << (i % 8)) & 0xFF
            elif (ref_spad_map[i // 8] >> (i % 8)) & 0x1 > 0:
                spads_enabled += 1
        self.wr(GLOBAL_CONFIG_SPAD_ENABLES_REF_0, bytes(ref_spad_map))
        self._wr_pairs(TUNING_SETTINGS)
        self.wr(SYSTEM_INTERRUPT_CONFIG_GPIO, 0x04)
        gpio_hv_mux_active_high = self.rd8(GPIO_HV_MUX_ACTIVE_HIGH)
        self.wr(GPIO_HV_MUX_ACTIVE_HIGH, gpio_hv_mux_active_high & ~0x10 & 0xFF)  # active low
        self.wr(SYSTEM_INTERRUPT_CLEAR, 0x01)
        chip_default_budget_us = self.get_measurement_timing_budget()
        self.wr(SYSTEM_SEQUENCE_CONFIG, 0xE8)
        # The library restores the budget it just read; this driver applies the configured one.
        self.set_measurement_timing_budget(self.budget_us)
        self.wr(SYSTEM_SEQUENCE_CONFIG, 0x01)
        self._perform_single_ref_calibration(0x40)
        self.wr(SYSTEM_SEQUENCE_CONFIG, 0x02)
        self._perform_single_ref_calibration(0x00)
        # "Restore the previous Sequence Config".
        self.wr(SYSTEM_SEQUENCE_CONFIG, 0xE8)
        return {
            "mode": "single-shot",
            "budget_ms": self.settings["budget_ms"],
            "period_s": self.period_s,
            "id_regs": ident.hex(),
            "stop_variable": self.stop_variable,
            "spad_count": spad_count,
            "spad_is_aperture": spad_is_aperture,
            "ref_spad_map_read": good_spad_map.hex(),
            "ref_spad_map_written": bytes(ref_spad_map).hex(),
            "chip_default_budget_us": chip_default_budget_us,
            "budget_us_readback": self.get_measurement_timing_budget(),
            "sequence_config": self.rd8(SYSTEM_SEQUENCE_CONFIG),
            "msrc_config_control": self.rd8(MSRC_CONFIG_CONTROL),
            "signal_rate_limit_mcps": self._rd16(FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT) / (1 << 7),
            "interrupt_config_gpio": self.rd8(SYSTEM_INTERRUPT_CONFIG_GPIO),
        }

    def measure(self, t_ns):
        # Clear a flag a failed cycle may have left set (an error between "range ready" and the
        # clear below): SYSRANGE_START does not clear it, so every later cycle would otherwise
        # read the previous conversion, one range late, with no error.
        self.wr(SYSTEM_INTERRUPT_CLEAR, 0x01)
        self._stop_variable_dance(last=False)
        t_start = yield 0.0  # resumed just before SYSRANGE_START is written
        self._stop_variable_dance(last=True)  # ends with SYSRANGE_START = 0x01: the laser fires
        yield 0.015
        timeout = 0.5
        yield from wait_until(lambda: self.rd8(SYSRANGE_START) & 0x01 == 0, CYCLE_POLL_S, timeout, "start bit to clear")
        yield from wait_until(lambda: self.rd8(RESULT_INTERRUPT_STATUS) & 0x07 != 0, CYCLE_POLL_S, timeout, "range ready")
        block = self.rd(RESULT_RANGE_STATUS, 12)
        self.wr(SYSTEM_INTERRUPT_CLEAR, 0x01)
        raw_mm = (block[10] << 8) | block[11]
        status = block[0]
        return [
            Reading("range_mm", raw_mm, raw_mm, t_start),
            Reading("range_status", (status >> 3) & 0x0F, status, t_start),
        ]

    def shutdown(self):
        # Leave bank 0 with 0x80 = 0 whatever the last cycle was interrupted in.
        self._wr_pairs(BANK0_TAIL)


# The library's tuning-settings blob (Pololu/ST), in its order, one (register, value) per write.
# 0xFF is the page selector; the last entries restore the sequence config and unlock the bank.
TUNING_SETTINGS = (
    (0xFF, 0x01), (0x00, 0x00), (0xFF, 0x00), (0x09, 0x00), (0x10, 0x00), (0x11, 0x00),
    (0x24, 0x01), (0x25, 0xFF), (0x75, 0x00), (0xFF, 0x01), (0x4E, 0x2C), (0x48, 0x00),
    (0x30, 0x20), (0xFF, 0x00), (0x30, 0x09), (0x54, 0x00), (0x31, 0x04), (0x32, 0x03),
    (0x40, 0x83), (0x46, 0x25), (0x60, 0x00), (0x27, 0x00), (0x50, 0x06), (0x51, 0x00),
    (0x52, 0x96), (0x56, 0x08), (0x57, 0x30), (0x61, 0x00), (0x62, 0x00), (0x64, 0x00),
    (0x65, 0x00), (0x66, 0xA0), (0xFF, 0x01), (0x22, 0x32), (0x47, 0x14), (0x49, 0xFF),
    (0x4A, 0x00), (0xFF, 0x00), (0x7A, 0x0A), (0x7B, 0x00), (0x78, 0x21), (0xFF, 0x01),
    (0x23, 0x34), (0x42, 0x00), (0x44, 0xFF), (0x45, 0x26), (0x46, 0x05), (0x40, 0x40),
    (0x0E, 0x06), (0x20, 0x1A), (0x43, 0x40), (0xFF, 0x00), (0x34, 0x03), (0x35, 0x44),
    (0xFF, 0x01), (0x31, 0x04), (0x4B, 0x09), (0x4C, 0x05), (0x4D, 0x04), (0xFF, 0x00),
    (0x44, 0x00), (0x45, 0x20), (0x47, 0x08), (0x48, 0x28), (0x67, 0x00), (0x70, 0x04),
    (0x71, 0x01), (0x72, 0xFE), (0x76, 0x00), (0x77, 0x00), (0xFF, 0x01), (0x0D, 0x01),
    (0xFF, 0x00), (0x80, 0x01), (0x01, 0xF8), (0xFF, 0x01), (0x8E, 0x01), (0x00, 0x01),
    (0xFF, 0x00), (0x80, 0x00),
)
