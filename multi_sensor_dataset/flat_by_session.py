#!/usr/bin/env python3
"""
flat_by_session.py: the share of exactly flat temperature windows per session and unit, pressure dataset

After WNN+QT at the reference configuration the two units of a pair differ in how often their temperature
window is exactly flat, in the same direction in every stable session; the direction reverses in one of the
BMP280's two forced-temperature captures. The pooled shares are in the multi-seed files
(`const_t_frac_dev1/2`); this script stores the per-session ones.

For each recording chunk of the sweep module (loaded from `pressure_dataset/revalidation/audit_dp_reversal.py`,
as agg_utility.py does) the reference hybrid is applied with that script's own `apply_defense`
(`hybrid_0.25_3.0`: Δ_T = 0.25 °C, the sensor's reference Δ_P; the notch demeans per chunk), the temperature is
cut into the sweeps' windows (WS samples, stride SS), and a window counts as flat when all its samples are equal.

Usage:  python flat_by_session.py --sensor BMP280|MS5607|LPS22HB
Output: flat_by_session/flat_<SENSOR>.csv  (sensor, session, unit, n_windows, n_flat, flat_frac); the session
        `pooled` is every window of the unit.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agg_utility as U                      # noqa: E402

OUT = os.path.join(HERE, 'flat_by_session')
DEFENCE = 'hybrid_0.25_3.0'
COLUMNS = ['sensor', 'session', 'unit', 'n_windows', 'n_flat', 'flat_frac']


def flat_count(x, ws, ss):
    """(windows, flat windows) of one stream: windows of ws samples every ss, flat = all samples equal."""
    x = np.asarray(x, float)
    starts = range(0, len(x) - ws + 1, ss)
    flat = sum(1 for i in starts if np.ptp(x[i:i + ws]) == 0)
    return len(starts), flat


def rows_for(sensor, chunks, apply_defense, cfg, ws, ss):
    """One row per (session, unit) in file order, then the pooled row of each unit."""
    acc = {}
    for ch in chunks:
        t, _ = apply_defense(np.asarray(ch['temperature_C'], float), np.asarray(ch['pressure_Pa'], float), cfg, None)
        n, f = flat_count(t, ws, ss)
        for key in ((ch['label'], int(ch['sensor_id'])), ('pooled', int(ch['sensor_id']))):
            a = acc.setdefault(key, [0, 0])
            a[0] += n
            a[1] += f
    order = sorted(acc, key=lambda k: (k[0] == 'pooled', ))            # sessions as met, pooled last
    return [dict(sensor=sensor, session=s, unit=u, n_windows=acc[(s, u)][0], n_flat=acc[(s, u)][1],
                 flat_frac=acc[(s, u)][1] / acc[(s, u)][0]) for s, u in order if acc[(s, u)][0]]


def write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv=None, loader=U.load, out_root=OUT):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensor', choices=U.SENSORS, required=True)
    a = ap.parse_args(argv)
    AD = loader(a.sensor)
    rows = rows_for(a.sensor, AD.P.RAW_CHUNKS, AD.apply_defense, AD.DEFENSES[DEFENCE], AD.P.WS, AD.P.SS)
    print(write(rows, os.path.join(out_root, f'flat_{a.sensor}.csv')))
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
