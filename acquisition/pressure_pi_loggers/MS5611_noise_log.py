#!/usr/bin/env python3
import time
import subprocess
import csv
import sys
import argparse
from smbus2 import SMBus

I2C_BUS = 1

# MS5611 Commands
CMD_RESET = 0x1E
CMD_ADC_READ = 0x00
CMD_PROM_READ = 0xA0

# Sensors configuration
SENSORS = [
    {"name": "MS5611_1", "addr": 0x76, "label": 1},
    {"name": "MS5611_2", "addr": 0x77, "label": 2},
]

# Oversampling settings (OSR)
# Maps user arg to (Command Offset, Delay in seconds)
# Delays based on datasheet max conversion times + safety margin
OS_MAP = {
    256:  {'hex': 0x00, 'delay': 0.002},  # ~0.60ms
    512:  {'hex': 0x02, 'delay': 0.003},  # ~1.17ms
    1024: {'hex': 0x04, 'delay': 0.004},  # ~2.28ms
    2048: {'hex': 0x06, 'delay': 0.006},  # ~4.54ms
    4096: {'hex': 0x08, 'delay': 0.015}   # ~9.04ms -> bumped to 15ms for safety
}

# Calibration parameter names 
CAL_KEYS = ["C1", "C2", "C3", "C4", "C5", "C6"]

def robust_write_byte(bus, addr, val, retries=3):
    """Writes a byte with retry logic for intermittent I2C noise."""
    for i in range(retries):
        try:
            bus.write_byte(addr, val)
            return True
        except OSError:
            time.sleep(0.01)
    return False

def reset_sensor(bus, addr):
    """Send reset command to MS5611."""
    if not robust_write_byte(bus, addr, CMD_RESET):
        raise OSError(f"Failed to reset sensor at 0x{addr:02X}")
    time.sleep(0.01) # Wait for reload after reset

def read_calibration(bus, addr):
    """Read calibration parameters C1-C6 from PROM."""
    c_data = []
    
    # Ensure sensor is reset and PROM loaded
    reset_sensor(bus, addr)
    
    # Read coefficients 1 through 6
    # (Address 0 is factory data, Address 7 is CRC)
    for i in range(1, 7):
        cmd = CMD_PROM_READ + (i * 2)
        
        # Retry loop for reading PROM
        val = None
        for _ in range(3):
            try:
                # SMBus read_word_data returns Little Endian (Low byte first).
                # MS5611 sends Big Endian (High byte first).
                # We read it as LE and swap bytes.
                raw = bus.read_word_data(addr, cmd)
                val = ((raw & 0xFF) << 8) | ((raw >> 8) & 0xFF)
                break
            except OSError:
                time.sleep(0.01)
        
        if val is None:
            raise OSError(f"Failed to read coeff {i} from 0x{addr:02X}")
        c_data.append(val)
            
    return tuple(c_data)

def read_raw_data(bus, addr, os_hex, delay):
    """
    Trigger measurement and read raw data.
    MS5611 requires two separate conversion sequences for Pressure (D1) and Temp (D2).
    """
    
    # Measure Pressure (D1)
    # Write conversion command (0x40 + offset)
    if not robust_write_byte(bus, addr, 0x40 + os_hex):
        raise OSError("Failed to write D1 command")
    
    # Wait for conversion to complete
    time.sleep(delay)
    
    # Send ADC Read command (0x00) and Read 3 bytes [MSB, Mid, LSB]
    # SMBus read_i2c_block_data writes the command (0x00) then reads the block.
    # We do NOT need to write 0x00 manually before this.
    d1_bytes = bus.read_i2c_block_data(addr, CMD_ADC_READ, 3)
    adc_p = (d1_bytes[0] << 16) | (d1_bytes[1] << 8) | d1_bytes[2]
    
    # Measure Temperature (D2)
    # Write conversion command (0x50 + offset)
    if not robust_write_byte(bus, addr, 0x50 + os_hex):
        raise OSError("Failed to write D2 command")
        
    time.sleep(delay)
    
    # Read D2
    d2_bytes = bus.read_i2c_block_data(addr, CMD_ADC_READ, 3)
    adc_t = (d2_bytes[0] << 16) | (d2_bytes[1] << 8) | d2_bytes[2]
    
    return adc_t, adc_p

def compensate(adc_t, adc_p, cal):
    """
    Calculate Temp and Pressure using MS5611 datasheet formulas.
    Includes 2nd order temperature compensation.
    """
    D2 = adc_t
    D1 = adc_p
    C1, C2, C3, C4, C5, C6 = cal
    
    # 1st Order Calculation
    # dT = D2 - T_REF = D2 - C5 * 2^8
    dT = D2 - (C5 * 256)
    
    # Actual Temp = 2000 + dT * TEMPSENS / 2^23
    # Result is in 0.01 degC
    TEMP = 2000 + int((dT * C6) / 8388608)
    
    # Offset at actual temp
    # OFF = C2 * 2^16 + (C4 * dT) / 2^7
    OFF = (C2 * 65536) + int((C4 * dT) / 128)
    
    # Sensitivity at actual temp
    # SENS = C1 * 2^15 + (C3 * dT) / 2^8
    SENS = (C1 * 32768) + int((C3 * dT) / 256)
    
    # 2nd Order Compensation (Low Temp < 20C)
    if TEMP < 2000:
        T2 = int((dT**2) / 2147483648) # 2^31
        OFF2 = 5 * ((TEMP - 2000)**2) // 2
        SENS2 = 5 * ((TEMP - 2000)**2) // 4
        
        if TEMP < -1500: # Very low temp < -15C
            OFF2 = OFF2 + 7 * ((TEMP + 1500)**2)
            SENS2 = SENS2 + 11 * ((TEMP + 1500)**2) // 2
            
        TEMP = TEMP - T2
        OFF = OFF - OFF2
        SENS = SENS - SENS2
        
    # Final Pressure Calculation
    # P = (D1 * SENS / 2^21 - OFF) / 2^15
    # Result is in 0.01 mbar
    P_raw = (int((D1 * SENS) / 2097152) - OFF) // 32768
    
    # Conversions:
    # TEMP is 0.01 C -> Float C
    T_final = float(TEMP) / 100.0
    
    # P_raw is 0.01 mbar. 
    # 0.01 mbar = 1 Pascal.
    # So P_raw integer value is exactly Pascals.
    P_final = float(P_raw)
    
    return T_final, P_final

def read_pmic():
    try:
        result = subprocess.run(['vcgencmd', 'pmic_read_adc'],
                                capture_output=True, text=True, timeout=1)
        rails = []
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if '_V' in line or '_A' in line:
                    parts = line.split('=')
                    if len(parts) == 2:
                        rails.append((parts[0].strip(), parts[1].strip()))
        return rails
    except Exception:
        return []

def main():
    parser = argparse.ArgumentParser(description='Log MS5611 Data (Raw & Calculated)')
    parser.add_argument('outfile', nargs='?', default="dual_ms5611_log.csv")
    parser.add_argument('--power', action='store_true', help="Log PMIC power data")
    parser.add_argument('--os', type=int, default=4096, choices=[256, 512, 1024, 2048, 4096], 
                        help="Oversampling Ratio (default 4096)")
    parser.add_argument('--filter', type=int, default=0, help="Ignored for MS5611 (kept for compat)")
    args = parser.parse_args()

    # Pre-calculate settings
    os_hex = OS_MAP[args.os]['hex']
    delay = OS_MAP[args.os]['delay']

    print(f"Log: {args.outfile} | OS: {args.os} | Filter: N/A")

    with SMBus(I2C_BUS) as bus:
        calibrations = {}
        
        # Init sequence
        for sensor in SENSORS:
            addr = sensor["addr"]
            try:
                # For MS5611, successful reset and PROM read confirms presence
                print(f"[INFO] Initializing {sensor['name']} (0x{addr:02X})...")
                calibrations[addr] = read_calibration(bus, addr)
                print(f"[INFO] {sensor['name']} Calibration Loaded: {calibrations[addr]}")
            except Exception as e:
                print(f"[ERROR] Init failed for {sensor['name']}: {e}")
                return

        with open(args.outfile, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['ts', 'sensor', 'label', 'measurement', 'rail', 'val', 'event'])

            ts_start = int(time.time() * 1000)
            
            # Configuration metadata
            writer.writerow([ts_start, 'SYSTEM', 0, args.os, 'config_oversampling', f'{args.os}', 'config'])
            writer.writerow([ts_start, 'SYSTEM', 0, 0, 'config_filter', 'N/A', 'config'])
            
            # Calibration data
            print("[INFO] Saving calibration data to CSV...")
            for sensor in SENSORS:
                addr = sensor["addr"]
                name = sensor["name"]
                label = sensor["label"]
                cal_values = calibrations[addr]
                
                for i, val in enumerate(cal_values):
                    key_name = CAL_KEYS[i]
                    writer.writerow([ts_start, name, label, val, key_name, str(val), 'calibration'])
            
            print("[INFO] Starting logging loop...")

            try:
                while True:
                    ts = int(time.time() * 1000)
                    for sensor in SENSORS:
                        addr = sensor["addr"]
                        name = sensor["name"]
                        label = sensor["label"]

                        try:
                            # Read Raw
                            adc_t, adc_p = read_raw_data(bus, addr, os_hex, delay)
                            
                            # Compensate
                            T, P = compensate(adc_t, adc_p, calibrations[addr])
                            
                            # Standard outputs
                            writer.writerow([ts, name, label, T, 'temperature_C', f'{T}', 'sample'])
                            writer.writerow([ts, name, label, P, 'pressure_Pa', f'{P}', 'sample'])
                            # Raw outputs
                            writer.writerow([ts, name, label, adc_t, 'raw_adc_temp', f'{adc_t}', 'raw'])
                            writer.writerow([ts, name, label, adc_p, 'raw_adc_press', f'{adc_p}', 'raw'])

                            if args.power:
                                for rail, val in read_pmic():
                                    writer.writerow([ts, name, label, '', rail, val, 'sample'])
                            
                            writer.writerow([ts, name, label, '', 'MARK', label, 'trigger'])

                        except OSError as e:
                            print(f"[FAIL] {name} dropped frame: {e}")
                            # Reset sensor on failure to clear stuck state
                            try: reset_sensor(bus, addr)
                            except: pass
                        
                        # Small delay between sensors
                        time.sleep(0.02)

                    # Loop delay
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\nLogging stopped.")

if __name__ == "__main__":
    main()
