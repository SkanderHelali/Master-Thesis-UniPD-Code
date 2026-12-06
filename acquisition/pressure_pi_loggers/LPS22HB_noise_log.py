#!/usr/bin/env python3
import time
import subprocess
import csv
import sys
import argparse
from smbus2 import SMBus

I2C_BUS = 1
LPS22HB_CHIP_ID = 0xB1

# Register addresses
REG_WHO_AM_I = 0x0F
REG_CTRL_REG1 = 0x10
REG_CTRL_REG2 = 0x11
REG_STATUS = 0x27

# Data Registers
REG_PRESS_OUT_XL = 0x28
REG_PRESS_OUT_L = 0x29
REG_PRESS_OUT_H = 0x2A
REG_TEMP_OUT_L = 0x2B
REG_TEMP_OUT_H = 0x2C

SENSORS = [
    {"name": "LPS22HB_1", "addr": 0x5C, "label": 1},
    {"name": "LPS22HB_2", "addr": 0x5D, "label": 2},
]

# Output Data Rate mapping (Hz -> bit configuration)
ODR_MAP = {1: 0x01, 10: 0x02, 25: 0x03, 50: 0x04, 75: 0x05}

def robust_write_byte(bus, addr, reg, val, retries=3):
    """Writes a byte with retry logic for intermittent I2C noise."""
    for i in range(retries):
        try:
            bus.write_byte_data(addr, reg, val)
            return True
        except OSError:
            time.sleep(0.01)
    return False

def trigger_one_shot(bus, addr):
    """Trigger a single measurement by setting ONE_SHOT bit in CTRL_REG2."""
    # Write 0x01: Sets ONE_SHOT (Bit 0) and explicitly keeps IF_ADD_INC (Bit 4) at 0
    if not robust_write_byte(bus, addr, REG_CTRL_REG2, 0x01):
        raise OSError("Failed to trigger ONE_SHOT measurement")

def read_raw_data(bus, addr, is_oneshot=False):
    """Wait for data ready and read safely using single-byte reads."""
    
    if is_oneshot:
        trigger_one_shot(bus, addr)
        time.sleep(0.01) 
    
    # Poll Status Register: Wait until Pressure (Bit 0) and Temp (Bit 1) are ready
    ready = False
    for _ in range(40):
        try:
            status = bus.read_byte_data(addr, REG_STATUS)
            if (status & 0x03) == 0x03:
                ready = True
                break
        except OSError:
            pass 
        time.sleep(0.002)
    
    if not ready:
        raise OSError("Sensor timeout waiting for data ready")

    # When BDU=1 over I2C, IF_ADD_INC must be 0 and ONLY single-byte reads are allowed.
    # To prevent mixing data, PRESS_OUT_H (0x2A) MUST be the last address read.
    try:
        t_l = bus.read_byte_data(addr, REG_TEMP_OUT_L)
        t_h = bus.read_byte_data(addr, REG_TEMP_OUT_H)
        p_xl = bus.read_byte_data(addr, REG_PRESS_OUT_XL)
        p_l = bus.read_byte_data(addr, REG_PRESS_OUT_L)
        p_h = bus.read_byte_data(addr, REG_PRESS_OUT_H) # Unlocks registers for next update
    except OSError:
        raise OSError("Failed to read all bytes after data ready")

    # 24-bit Pressure (Two's Complement)
    adc_p = p_xl | (p_l << 8) | (p_h << 16)
    if adc_p & 0x800000:
        adc_p -= 0x1000000

    # 16-bit Temperature (Two's Complement)
    adc_t = t_l | (t_h << 8)
    if adc_t & 0x8000:
        adc_t -= 0x10000

    return adc_t, adc_p

def compensate(adc_t, adc_p):
    T = adc_t / 100.0                       
    p_hPa = adc_p / 4096.0                  
    P = p_hPa * 100.0 # Converted to Pascals                 
    
    return T, P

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
    parser = argparse.ArgumentParser(description='Log LPS22HB Data (Hybrid One-Shot/Continuous)')
    parser.add_argument('outfile', nargs='?', default="dual_lps22hb_log.csv")
    parser.add_argument('--power', action='store_true', help="Log PMIC power data")
    parser.add_argument('--odr', type=int, default=25, choices=[1, 10, 25, 50, 75], help="Continuous Mode Output Data Rate (Hz)")
    parser.add_argument('--lpfp', type=int, default=0, choices=[0, 1, 2], help="Low Pass Filter (0=Off/One-Shot, 1=ODR/9, 2=ODR/20)")
    args = parser.parse_args()

    # Determine mode based on whether the user wants the filter
    is_oneshot = (args.lpfp == 0)

    # Configure CTRL_REG1
    # Bits [6:4] ODR | Bit [3] EN_LPFP | Bit [2] LPFP_CFG | Bit [1] BDU | Bit [0] SIM
    if is_oneshot:
        # Power down / One-Shot Mode (ODR = 000), BDU = 1
        ctrl1_byte = (0x00 << 4) | (1 << 1)
        mode_str = "One-Shot (~4-5Hz)"
        lpfp_str = "Off"
    else:
        # Continuous Mode
        odr_bits = ODR_MAP[args.odr]
        lpfp_cfg = 1 if args.lpfp == 2 else 0
        ctrl1_byte = (odr_bits << 4) | (1 << 3) | (lpfp_cfg << 2) | (1 << 1)
        mode_str = f"Continuous ({args.odr}Hz)"
        lpfp_str = "ODR/9" if args.lpfp == 1 else "ODR/20"

    print(f"Log: {args.outfile} | Mode: {mode_str} | Filter: {lpfp_str}")

    with SMBus(I2C_BUS) as bus:
        for sensor in SENSORS:
            addr = sensor["addr"]
            try:
                # 1. ID Check
                chip_id = 0
                for _ in range(3):
                    try:
                        chip_id = bus.read_byte_data(addr, REG_WHO_AM_I)
                        break
                    except OSError: time.sleep(0.1)
                
                if chip_id == LPS22HB_CHIP_ID:
                    print(f"[INFO] {sensor['name']} (0x{addr:02X}) Detected")
                else:
                    print(f"[WARN] {sensor['name']} (0x{addr:02X}) Wrong ID: 0x{chip_id:02X}")

                # 2. Set CTRL_REG2 to 0x00 to strictly disable IF_ADD_INC for BDU safety
                bus.write_byte_data(addr, REG_CTRL_REG2, 0x00)

                # 3. Apply CTRL_REG1 (Starts Continuous or puts into Power-Down/One-Shot)
                bus.write_byte_data(addr, REG_CTRL_REG1, ctrl1_byte)
            
            except Exception as e:
                print(f"[ERROR] Init failed for {sensor['name']}: {e}")
                return

        with open(args.outfile, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['ts', 'sensor', 'label', 'measurement', 'rail', 'val', 'event'])

            ts_start = int(time.time() * 1000)
            
            writer.writerow([ts_start, 'SYSTEM', 0, args.odr, 'config_odr', mode_str, 'config'])
            writer.writerow([ts_start, 'SYSTEM', 0, args.lpfp, 'config_lpfp', lpfp_str, 'config'])
            
            print("[INFO] Starting logging loop...")

            try:
                while True:
                    ts = int(time.time() * 1000)
                    for sensor in SENSORS:
                        addr = sensor["addr"]
                        name = sensor["name"]
                        label = sensor["label"]

                        try:
                            adc_t, adc_p = read_raw_data(bus, addr, is_oneshot=is_oneshot)
                            T, P = compensate(adc_t, adc_p)
                            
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
                        
                        if is_oneshot:
                            time.sleep(0.05) # BMP280 natural gap between sensors

                    if is_oneshot:
                        time.sleep(0.13) # BMP280 natural gap at loop end
                    else:
                        # If continuous, sync loop roughly with chosen ODR
                        time.sleep(max(0, (1.0 / args.odr) - 0.02))
                    
            except KeyboardInterrupt:
                print("\nLogging stopped.")

if __name__ == "__main__":
    main()
