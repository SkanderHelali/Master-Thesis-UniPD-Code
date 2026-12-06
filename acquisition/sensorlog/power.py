"""The Pi's supply, as the firmware and the kernel see it, for the SYSTEM rows.

The rig runs from a wall supply whose contacts can flicker, so every run records what the supply
did. Three sources, all readable as user `pi`:

- `vcgencmd get_throttled`: the firmware's flags. Bits 0-3 are the state now (under-voltage, ARM
  frequency capped, throttled, soft temperature limit), bits 16-19 the same since boot (sticky).
  Read once a minute; the sticky bits only say that something happened at least once since boot.
- `vcgencmd pmic_read_adc EXT5V_V`: the 5 V input at the PMIC, one reading a minute.
- `in0_lcrit_alarm` of the `rpi_volt` hwmon device: the kernel's under-voltage alarm, which its
  driver refreshes from the firmware every 2 s. A plain sysfs read, so the session polls it once
  a second and logs every change, which the sticky bits cannot show after the first event.

Every reader returns None where the source is missing (the laptop, a kernel without the driver).
"""

import glob
import os
import re
import subprocess

HWMON = "/sys/class/hwmon"
THROTTLED_FLAGS = {
    0: "under-voltage",
    1: "arm-frequency-capped",
    2: "throttled",
    3: "soft-temperature-limit",
    16: "under-voltage-occurred",
    17: "arm-frequency-capping-occurred",
    18: "throttling-occurred",
    19: "soft-temperature-limit-occurred",
}
LIVE_MASK = 0xF


def decode_throttled(value):
    return [name for bit, name in sorted(THROTTLED_FLAGS.items()) if value >> bit & 1]


def find_undervoltage_alarm(root=HWMON):
    for d in sorted(glob.glob(os.path.join(root, "hwmon*"))):
        try:
            with open(os.path.join(d, "name")) as f:
                name = f.read().strip()
        except OSError:
            continue
        path = os.path.join(d, "in0_lcrit_alarm")
        if name == "rpi_volt" and os.path.exists(path):
            return path
    return None


class Power:
    def __init__(self, hwmon=HWMON, run=subprocess.run):
        self.run = run
        self.alarm_path = find_undervoltage_alarm(hwmon)
        self.alarm = 0
        self.events = 0  # rising edges since the last `take_events`

    def vcgencmd(self, *args):
        try:
            out = self.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    def throttled(self):
        """The flag word as an int ("throttled=0x50005"), or None."""
        text = self.vcgencmd("get_throttled") or ""
        m = re.fullmatch(r"throttled=(0x[0-9a-fA-F]+)", text)
        return int(m.group(1), 16) if m else None

    def ext5v(self):
        """The 5 V input in volts ("EXT5V_V volt(24)=5.01562000V"), or None."""
        m = re.search(r"=([0-9.]+)V$", self.vcgencmd("pmic_read_adc", "EXT5V_V") or "")
        return float(m.group(1)) if m else None

    def poll_alarm(self):
        """The alarm's new state (0 or 1) when it changed since the last poll, else None."""
        if self.alarm_path is None:
            return None
        try:
            with open(self.alarm_path) as f:
                state = int(f.read().strip())
        except (OSError, ValueError):
            return None
        if state == self.alarm:
            return None
        self.alarm = state
        if state:
            self.events += 1
        return state

    def take_events(self):
        n, self.events = self.events, 0
        return n
