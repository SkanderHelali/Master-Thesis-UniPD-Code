"""Driver registry: model name (as in the config file) -> driver class."""

from .adxl343 import ADXL343
from .ags02ma import AGS02MA
from .apds9960 import APDS9960
from .bmp280 import BMP280
from .ens160 import ENS160
from .lis3dh import LIS3DH
from .lis3mdl import LIS3MDL
from .lps22hb import LPS22HB
from .ltr390 import LTR390
from .mlx90393 import MLX90393
from .ms5607 import MS5607
from .msa311 import MSA311
from .sgp40 import SGP40
from .tmag5273 import TMAG5273
from .tsl2591 import TSL2591
from .vcnl4040 import VCNL4040
from .veml7700 import VEML7700
from .vl53l0x import VL53L0X

DRIVERS = {
    cls.MODEL: cls
    for cls in (ADXL343, AGS02MA, APDS9960, BMP280, ENS160, LIS3DH, LIS3MDL, LPS22HB, LTR390, MLX90393, MS5607, MSA311, SGP40, TMAG5273, TSL2591, VCNL4040, VEML7700, VL53L0X)
}
