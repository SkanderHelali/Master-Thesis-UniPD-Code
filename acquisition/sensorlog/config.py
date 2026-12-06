"""The rig description, read from a TOML file and checked before anything touches a bus.

    [campaign]                      # all optional
    data_dir = "~/campaign/raw"
    status_interval_s = 60
    rotate_s = 3600                 # start a new part file this often (the old one is gzipped)
    min_free_gb = 2.0               # stop the session cleanly below this
    sync_s = 5.0                    # flush and fdatasync the open parts this often (a cut loses less)
    ntp_wait_s = 600                # `resume`: wait this long for NTP before starting unsynchronised
    start_attempts = 3              # `resume`: tries before a still-missing unit is let go (resumes only)
    start_retry_s = 15              # `resume`: between those tries

    [[bus]]                         # one per (slot, role); both slots need every role used
    slot = "A"                      # A or B
    role = "main"                   # free name that devices refer to
    i2c = 2                         # /dev/i2c-N
    mux = 0x70                      # PCA9548 address; omit when the devices sit on the bus itself

    [[device]]                      # one per model; settings apply to both units
    model = "LIS3DH"
    role = "main"                   # default "main"
    channel = 0                     # mux channel, required on a muxed bus, forbidden otherwise
    units = [{ label = 1, id = "LIS3DH-1", address = 0x18 }, { label = 2, id = "LIS3DH-2", address = 0x18 }]
    settings = { odr_hz = 100 }
    phase_s = 0.0                   # optional: start this model's grid this much after the others

Both slots use the same channel for a model, so the two mux boards carry identical tables. A
physical bus may be shared by both slots only without a mux (a bench set-up).
`phase_s` gives emitters of different models their own windows in a shared period, so one model's
light never lands in another's measurement; slot B adds half a period on top for
INTERLEAVE drivers.
"""

import tomllib
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

from .drivers import DRIVERS

SLOTS = ("A", "B")
DEFAULTS = {"data_dir": "~/campaign/raw", "status_interval_s": 60.0, "rotate_s": 3600.0, "min_free_gb": 2.0,
            "sync_s": 5.0, "ntp_wait_s": 600.0, "start_attempts": 3, "start_retry_s": 15.0}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class BusSpec:
    slot: str
    role: str
    i2c: int
    mux: Optional[int]


@dataclass(frozen=True)
class UnitSpec:
    label: int
    id: str
    address: int


@dataclass(frozen=True)
class DeviceSpec:
    model: str
    role: str
    channel: Optional[int]
    units: tuple  # UnitSpec for label 1, then label 2
    settings: dict
    phase_s: float = 0.0

    def unit(self, label):
        return self.units[label - 1]


@dataclass(frozen=True)
class Config:
    path: str
    text: str
    data_dir: str
    status_interval_s: float
    rotate_s: float
    min_free_gb: float
    sync_s: float
    ntp_wait_s: float
    start_attempts: int
    start_retry_s: float
    buses: tuple
    devices: tuple

    def bus(self, slot, role):
        for b in self.buses:
            if b.slot == slot and b.role == role:
                return b
        raise ConfigError(f"no bus for slot {slot}, role {role!r}")

    def device(self, model):
        for d in self.devices:
            if d.model == model:
                return d
        raise ConfigError(f"model {model!r} not in the config; configured: {[d.model for d in self.devices]}")

    @property
    def models(self):
        return [d.model for d in self.devices]


def load(path):
    with open(path, "rb") as f:
        text = f.read().decode("utf-8")
    return parse(text, str(path))


def _need(table, key, kind, where):
    if key not in table:
        raise ConfigError(f"{where}: missing {key!r}")
    value = table[key]
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ConfigError(f"{where}: {key} = {value!r} is not {kind.__name__}")
    return value


def _unknown(table, allowed, where):
    extra = sorted(set(table) - set(allowed))
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra}")


def parse(text, path="<string>"):
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    _unknown(raw, ("campaign", "bus", "device"), path)
    campaign = {**DEFAULTS, **raw.get("campaign", {})}
    _unknown(campaign, DEFAULTS, f"{path} [campaign]")
    if not campaign["sync_s"] > 0 or campaign["start_attempts"] < 1:
        raise ConfigError(f"{path} [campaign]: sync_s must be > 0 and start_attempts >= 1")
    buses = tuple(_bus(b, f"{path} [[bus]] #{i + 1}") for i, b in enumerate(raw.get("bus", [])))
    devices = tuple(_device(d, f"{path} [[device]] #{i + 1}") for i, d in enumerate(raw.get("device", [])))
    cfg = Config(
        path=path,
        text=text,
        data_dir=str(campaign["data_dir"]),
        status_interval_s=float(campaign["status_interval_s"]),
        rotate_s=float(campaign["rotate_s"]),
        min_free_gb=float(campaign["min_free_gb"]),
        sync_s=float(campaign["sync_s"]),
        ntp_wait_s=float(campaign["ntp_wait_s"]),
        start_attempts=int(campaign["start_attempts"]),
        start_retry_s=float(campaign["start_retry_s"]),
        buses=buses,
        devices=devices,
    )
    _check(cfg)
    return cfg


def _bus(t, where):
    _unknown(t, ("slot", "role", "i2c", "mux"), where)
    slot = _need(t, "slot", str, where)
    if slot not in SLOTS:
        raise ConfigError(f"{where}: slot {slot!r} is not one of {SLOTS}")
    mux = t.get("mux")
    if mux is not None and (not isinstance(mux, int) or not 0x70 <= mux <= 0x77):
        raise ConfigError(f"{where}: mux = {mux!r} is not a PCA9548 address (0x70-0x77)")
    return BusSpec(slot, _need(t, "role", str, where), _need(t, "i2c", int, where), mux)


def _device(t, where):
    _unknown(t, ("model", "role", "channel", "units", "settings", "phase_s"), where)
    model = _need(t, "model", str, where)
    if model not in DRIVERS:
        raise ConfigError(f"{where}: no driver for model {model!r}; known: {sorted(DRIVERS)}")
    cls = DRIVERS[model]
    where = f"{where} ({model})"
    channel = t.get("channel")
    if channel is not None and (not isinstance(channel, int) or not 0 <= channel <= 7):
        raise ConfigError(f"{where}: channel = {channel!r} is not 0-7")
    units = []
    for u in t.get("units", []):
        _unknown(u, ("label", "id", "address"), where)
        address = _need(u, "address", int, where)
        if cls.ADDRESSES and address not in cls.ADDRESSES:
            raise ConfigError(f"{where}: address {address:#04x} not one of {[hex(a) for a in cls.ADDRESSES]}")
        units.append(UnitSpec(_need(u, "label", int, where), _need(u, "id", str, where), address))
    units.sort(key=lambda u: u.label)
    if [u.label for u in units] != [1, 2]:
        raise ConfigError(f"{where}: needs exactly two units, labels 1 and 2")
    settings = dict(t.get("settings", {}))
    try:
        period = cls(None, units[0].address, settings).period_s
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None
    phase = t.get("phase_s", 0.0)
    if isinstance(phase, bool) or not isinstance(phase, (int, float)) or not (phase == 0 or 0 < phase < period):
        raise ConfigError(f"{where}: phase_s = {phase!r} must be 0, or within the period ({period:g} s)")
    return DeviceSpec(model, t.get("role", "main"), channel, tuple(units), settings, float(phase))


def _check(cfg):
    seen = {}
    for b in cfg.buses:
        if (b.slot, b.role) in seen:
            raise ConfigError(f"{cfg.path}: two buses for slot {b.slot}, role {b.role!r}")
        seen[(b.slot, b.role)] = b
    for a, b in combinations(cfg.buses, 2):
        if a.i2c == b.i2c and (a.mux is not None or b.mux is not None):
            raise ConfigError(f"{cfg.path}: /dev/i2c-{a.i2c} is shared and muxed; give each slot its own bus")

    ids = [u.id for d in cfg.devices for u in d.units]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ConfigError(f"{cfg.path}: unit id(s) used twice: {dup}")
    if len(set(cfg.models)) != len(cfg.models):
        raise ConfigError(f"{cfg.path}: a model is listed twice")

    places = {}  # (i2c, channel) -> [(model, slot, possible addresses)]
    for d in cfg.devices:
        for slot in SLOTS:
            bus = cfg.bus(slot, d.role)
            if (bus.mux is None) != (d.channel is None):
                need = "needs a mux channel" if bus.mux is not None else "is on a bus without a mux: drop 'channel'"
                raise ConfigError(f"{cfg.path}: {d.model} {need} (slot {slot}, /dev/i2c-{bus.i2c})")
            addresses = {u.address for u in d.units}
            if bus.mux in addresses:
                raise ConfigError(f"{cfg.path}: {d.model} shares address {bus.mux:#04x} with the mux")
            places.setdefault((bus.i2c, d.channel), []).append((d, slot, addresses))
    for (i2c, channel), entries in places.items():
        where = f"/dev/i2c-{i2c}" + ("" if channel is None else f" channel {channel}")
        for (d1, _, a1), (d2, _, a2) in combinations(entries, 2):
            if d1 is d2:
                if d1.units[0].address == d1.units[1].address:
                    raise ConfigError(f"{cfg.path}: both {d1.model} units on {where} at {d1.units[0].address:#04x}")
            elif a1 & a2:
                raise ConfigError(f"{cfg.path}: {d1.model} and {d2.model} collide at {sorted(map(hex, a1 & a2))} on {where}")
