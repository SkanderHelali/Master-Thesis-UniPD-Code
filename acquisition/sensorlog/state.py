"""Campaign state that outlives a run: which unit sits in which slot, and who each unit is.

Kept as `campaign_state.json` in the data directory, rewritten atomically. The slot map starts
as unit 1 in slot A, unit 2 in slot B for every model; `swap` exchanges a model's units
and records when. Each run stores the map it ran with, so the next run knows which models
were swapped in between and writes `swap` rows for them. Identities are the chips' own serial
numbers or factory trims (where a chip has one), enrolled on the first run and checked on every
later one: a board that turns up in the wrong slot is refused rather than mislabelled.
"""

import json
import os

from .durable import write_json

FILENAME = "campaign_state.json"


class IdentityError(RuntimeError):
    pass


class State:
    def __init__(self, path, data=None):
        self.path = path
        self.data = data or {"slot_map": {}, "identities": {}, "last_run_map": {}, "swaps": [], "runs": []}

    @classmethod
    def load(cls, data_dir):
        path = os.path.join(data_dir, FILENAME)
        if not os.path.exists(path):
            return cls(path)
        with open(path, encoding="utf-8") as f:
            return cls(path, json.load(f))

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        write_json(self.path, self.data)

    def slot_map(self, model):
        """{"A": label, "B": label} for `model`."""
        return dict(self.data["slot_map"].get(model, {"A": 1, "B": 2}))

    def swap(self, models, when):
        for model in models:
            m = self.slot_map(model)
            self.data["slot_map"][model] = {"A": m["B"], "B": m["A"]}
        self.data["swaps"].append({"at": when, "models": sorted(models), "map": {m: self.slot_map(m) for m in sorted(models)}})

    def swapped_since_last_run(self, model):
        """(old map, new map) if `model` ran before with a different map, else None."""
        old = self.data["last_run_map"].get(model)
        new = self.slot_map(model)
        return (old, new) if old is not None and old != new else None

    def check_identity(self, unit_id, identity, others):
        """Raise if `identity` belongs to another unit or differs from what `unit_id` enrolled."""
        if identity is None:
            return "none"
        known = self.data["identities"]
        for other in others:
            if known.get(other) == identity:
                raise IdentityError(f"the chip expected to be {unit_id} identifies as {other}: swapped boards? run `swap` or fix the wiring")
        enrolled = known.get(unit_id)
        if enrolled is None:
            return "new"
        if enrolled != identity:
            raise IdentityError(f"{unit_id} identifies as {identity}, enrolled as {enrolled}: a different board?")
        return "ok"

    def begin_run(self, run, maps, identities):
        """Enrol identities and the maps at the start, so a run that dies still counts."""
        self.data["identities"].update({k: v for k, v in identities.items() if v is not None})
        self.data["last_run_map"].update(maps)
        self.data["runs"].append(dict(run))

    def end_run(self, run_id, **fields):
        for run in self.data["runs"]:
            if run["run"] == run_id:
                run.update(fields)
