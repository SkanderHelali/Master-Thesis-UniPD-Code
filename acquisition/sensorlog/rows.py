"""The CSV row format (the seven-column long format of the pressure loggers plus mcu_millis, read_order and slot) and the session time base.

Columns, in order:

    ts           wall-clock ms; session anchor + monotonic elapsed, so it never jumps with NTP
    sensor       unit id from the config file ("LIS3DH-1"), or SYSTEM / BUS-<n> for session rows
    label        unit number 1 or 2 (0 for session rows): the classifier's target
    measurement  the number: physical value of a sample, or a numeric setting
    rail         channel and unit ("accel_x_g", "pressure_Pa"), or the row's subject
    val          a sample's raw integer from the chip; JSON payload for every other event
    event        sample | burst | config | calibration | swap | status | error | start | stop | clock
    mcu_millis   monotonic ns of the acquisition (there is no MCU on this path)
    read_order   empty: no route puts both units of a pair on one controller
    slot         A or B: where the unit sat when the row was written

`measurement` is what the loaders of the pressure dataset read (`pd.to_numeric(df['measurement'])`), so the
first seven columns keep their meaning there; the last three are only appended.
"""

import datetime
import json

COLUMNS = ("ts", "sensor", "label", "measurement", "rail", "val", "event", "mcu_millis", "read_order", "slot")
SYSTEM = "SYSTEM"


def iso(ns):
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).isoformat(timespec="milliseconds")


def payload(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class TimeBase:
    """Maps monotonic ns to wall-clock ms from one anchor taken at session start."""

    def __init__(self, clock):
        self.mono0 = clock.monotonic_ns()
        self.wall0 = clock.time_ns()

    def ts_ms(self, mono_ns):
        return (self.wall0 + mono_ns - self.mono0) // 1_000_000

    def row(self, mono_ns, sensor, label, measurement, rail, val, event, slot):
        return (self.ts_ms(mono_ns), sensor, label, measurement, rail, val, event, mono_ns, "", slot)
