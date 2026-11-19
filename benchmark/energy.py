"""Whole-board energy per call on a Jetson, from the INA3221 input-rail power sensors in sysfs.

The rails refresh slower than one forecast, so energy is integrated over a run of calls long enough
to span many refreshes; ``energy_trustworthy`` records whether it did. Static power is included."""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from pathlib import Path

_TOTAL_RAIL_LABELS = ("VDD_IN", "VIN_SYS_5V0", "VDD_SYS_IN", "POM_5V_IN")


def _read(path: str) -> str | None:
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def discover_rails() -> dict:
    channels = []
    for hwmon in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name = _read(os.path.join(hwmon, "name")) or ""
        if "ina3221" not in name.lower():
            continue
        for label_path in sorted(glob.glob(os.path.join(hwmon, "in*_label"))):
            idx = Path(label_path).name.split("_")[0]        # e.g. "in1"
            label = _read(label_path) or idx
            n = idx.replace("in", "")
            p_path = os.path.join(hwmon, f"power{n}_input")
            v_path = os.path.join(hwmon, f"in{n}_input")
            c_path = os.path.join(hwmon, f"curr{n}_input")
            if os.path.exists(p_path):
                channels.append({"label": label, "mode": "power",
                                 "power_uw": p_path})
            elif os.path.exists(v_path) and os.path.exists(c_path):
                channels.append({"label": label, "mode": "volt_curr",
                                 "volt_mv": v_path, "curr_ma": c_path})

    total = None
    for want in _TOTAL_RAIL_LABELS:
        for ch in channels:
            if ch["label"].upper() == want:
                total = ch
                break
        if total is not None:
            break

    return {
        "available": bool(channels),
        "channels": channels,
        "total_rail": total["label"] if total else None,
        "total_is_sum_of_rails": total is None and bool(channels),
    }


def _read_watts(rails: dict) -> float | None:
    chans = rails["channels"]
    if not chans:
        return None
    if rails["total_rail"] is not None:
        chans = [c for c in chans if c["label"] == rails["total_rail"]]
    total = 0.0
    for ch in chans:
        if ch["mode"] == "power":
            v = _read(ch["power_uw"])
            if v is None:
                return None
            total += float(v) / 1e6                      # microwatts -> W
        else:
            mv, ma = _read(ch["volt_mv"]), _read(ch["curr_ma"])
            if mv is None or ma is None:
                return None
            total += (float(mv) / 1e3) * (float(ma) / 1e3)
    return total


def measure_update_period(rails: dict, seconds: float = 2.0,
                          poll_s: float = 0.005) -> float | None:
    if not rails.get("available"):
        return None
    chans = rails["channels"]
    if rails.get("total_rail"):
        chans = [c for c in chans if c["label"] == rails["total_rail"]]
    if not chans:
        return None
    ch = chans[0]
    path = ch["curr_ma"] if ch["mode"] == "volt_curr" else ch["power_uw"]

    changes, prev, t_end = [], None, time.time() + seconds
    while time.time() < t_end:
        v = _read(path)
        if v is not None and v != prev:
            if prev is not None:
                changes.append(time.time())
            prev = v
        time.sleep(poll_s)
    if len(changes) < 3:
        return None
    gaps = sorted(b - a for a, b in zip(changes, changes[1:]))
    return gaps[len(gaps) // 2]


class EnergySampler:

    def __init__(self, interval_s: float | None = None,
                 rails: dict | None = None):
        self.rails = rails if rails is not None else discover_rails()
        self.available = self.rails["available"]
        self.interval_s = 0.025 if interval_s is None else interval_s
        self.update_period_s = (measure_update_period(self.rails)
                                if self.available else None)

    def min_seconds_for(self, updates: int = 60) -> float:
        per = self.update_period_s or 0.1
        return max(4.0, min(10.0, updates * per))

    def idle_watts(self, seconds: float = 3.0) -> float | None:
        if not self.available:
            return None
        vals, t_end = [], time.time() + seconds
        while time.time() < t_end:
            w = _read_watts(self.rails)
            if w is not None:
                vals.append(w)
            time.sleep(self.interval_s)
        return sum(vals) / len(vals) if vals else None

    def measure(self):
        return _Measurement(self)


class _Measurement:
    def __init__(self, sampler: EnergySampler):
        self.s = sampler
        self.samples: list[tuple[float, float]] = []
        self.updates = 0
        self.energy_j: float | None = None
        self.mean_w: float | None = None
        self.peak_w: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self):
        prev = None
        while not self._stop.is_set():
            w = _read_watts(self.s.rails)
            if w is not None:
                self.samples.append((time.time(), w))
                if prev is None or w != prev:
                    self.updates += 1
                    prev = w
            time.sleep(self.s.interval_s)

    def __enter__(self):
        if self.s.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.t1 = time.time()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if len(self.samples) >= 2:
            e = 0.0
            for (ta, wa), (tb, wb) in zip(self.samples, self.samples[1:]):
                e += (wa + wb) / 2.0 * (tb - ta)           # trapezoid
            self.energy_j = e
            span = self.samples[-1][0] - self.samples[0][0]
            self.mean_w = e / span if span > 0 else None
            self.peak_w = max(w for _, w in self.samples)
        return False

    def as_dict(self, n_calls: int) -> dict:
        d = {
            "energy_available": self.s.available,
            "energy_samples": len(self.samples),
            "energy_updates": self.updates,
            "energy_update_period_s": (round(self.s.update_period_s, 4)
                                       if self.s.update_period_s else None),
            "energy_sample_interval_s": round(self.s.interval_s, 4),
            "energy_window_s": round(self.t1 - self.t0, 4),
            "total_rail": self.s.rails.get("total_rail"),
            "total_is_sum_of_rails": self.s.rails.get("total_is_sum_of_rails"),
        }
        if self.energy_j is not None and n_calls > 0:
            d.update({
                "energy_j_total": round(self.energy_j, 4),
                "mean_power_w": round(self.mean_w, 3) if self.mean_w else None,
                "peak_power_w": round(self.peak_w, 3) if self.peak_w else None,
                "energy_mj_per_call": round(self.energy_j / n_calls * 1e3, 4),
            })
        d["energy_trustworthy"] = bool(
            (self.t1 - self.t0) >= 3.0 and len(self.samples) >= 50)
        return d


def platform_record() -> dict:
    rec: dict = {}
    rec["model"] = _read("/sys/firmware/devicetree/base/model") or None
    rec["l4t"] = _read("/etc/nv_tegra_release") or None
    mode = _read("/var/lib/nvpmodel/status")
    rec["nvpmodel_status"] = mode
    temps = {}
    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t = _read(os.path.join(zone, "type"))
        v = _read(os.path.join(zone, "temp"))
        if t and v:
            temps[t] = round(float(v) / 1000.0, 1)
    rec["temps_c"] = temps
    rails = discover_rails()
    rec["power_rails"] = {"available": rails["available"],
                          "labels": [c["label"] for c in rails["channels"]],
                          "total_rail": rails["total_rail"]}
    return rec


if __name__ == "__main__":
    rails = discover_rails()
    print(json.dumps({"rails": rails, "platform": platform_record()}, indent=2))
    if rails["available"]:
        s = EnergySampler()
        print(f"idle power: {s.idle_watts(3.0):.3f} W")
    else:
        print("no INA3221 power rails found; energy will not be recorded")
