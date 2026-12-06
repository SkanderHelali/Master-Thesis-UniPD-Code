"""ST LPS22HB barometer, in the one-shot mode of the pressure dataset's logger.

Register sequence ported from `acquisition/pressure_pi_loggers/LPS22HB_noise_log.py`, which logged the
pressure dataset: power-down / one-shot (ODR = 000), BDU = 1, IF_ADD_INC = 0, single-byte reads
with PRESS_OUT_H read last (it releases the BDU lock). Sensitivities 4096 LSB/hPa and
100 LSB/°C.
"""

from ..driver import Driver, Reading, signed, wait_until

WHO_AM_I = 0x0F
CHIP_ID = 0xB1
CTRL_REG1 = 0x10
CTRL_REG2 = 0x11
STATUS = 0x27
PRESS_OUT_XL = 0x28
PRESS_OUT_L = 0x29
PRESS_OUT_H = 0x2A
TEMP_OUT_L = 0x2B
TEMP_OUT_H = 0x2C

CTRL1_ONESHOT_BDU = 0x02  # ODR = 000 (power-down / one-shot), LPFP off, BDU = 1
CTRL2_IDLE = 0x00  # IF_ADD_INC = 0, as BDU over I2C requires single-byte reads
CTRL2_ONE_SHOT = 0x01


class LPS22HB(Driver):
    MODEL = "LPS22HB"
    ADDRESSES = (0x5C, 0x5D)
    DEFAULTS = {"rate_hz": 5.0}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period_s = 1.0 / float(self.settings["rate_hz"])

    def probe(self):
        try:
            return self.rd8(WHO_AM_I) == CHIP_ID
        except OSError:
            return False

    def configure(self):
        self.wr(CTRL_REG2, CTRL2_IDLE)
        self.wr(CTRL_REG1, CTRL1_ONESHOT_BDU)
        return {
            "mode": "one-shot",
            "rate_hz": self.settings["rate_hz"],
            "ctrl_reg1": self.rd8(CTRL_REG1),
            "ctrl_reg2": self.rd8(CTRL_REG2),
        }

    def measure(self, t_ns):
        self.wr(CTRL_REG2, CTRL2_ONE_SHOT)
        yield 0.010
        yield from wait_until(lambda: self.rd8(STATUS) & 0x03 == 0x03, 0.002, 0.080)
        t_l = self.rd8(TEMP_OUT_L)
        t_h = self.rd8(TEMP_OUT_H)
        p_xl = self.rd8(PRESS_OUT_XL)
        p_l = self.rd8(PRESS_OUT_L)
        p_h = self.rd8(PRESS_OUT_H)  # last: releases the BDU lock
        adc_t = signed(t_l | (t_h << 8), 16)
        adc_p = signed(p_xl | (p_l << 8) | (p_h << 16), 24)
        return [
            Reading("temperature_C", adc_t / 100.0, adc_t, t_ns),
            Reading("pressure_Pa", adc_p * 100.0 / 4096.0, adc_p, t_ns),
        ]
