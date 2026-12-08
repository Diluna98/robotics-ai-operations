"""Best effort NVIDIA device telemetry. Device readings are not per-job energy attribution."""
import csv
import subprocess
import threading
import time
from pathlib import Path

FIELDS = ["index", "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu"]


def read_gpu():
    command = ["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
               "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3,
                                check=True)
        row = next(csv.reader(result.stdout.splitlines()), None)
        if not row or len(row) != len(FIELDS):
            return None
        data = {"timestamp":time.time()}
        for k, value in zip(FIELDS, row):
            if k in {"index", "name"}:
                data[k] = value.strip()
            else:
                try:
                    data[k] = float(value.strip())
                except ValueError:
                    data[k] = None
        return data
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
        return None


class GpuSampler:
    def __init__(self, path: Path, period_s: float = 1.0):
        self.path = Path(path)
        self.period_s = max(period_s, .2)
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop_event.is_set():
            sample = read_gpu()
            if sample:
                self.samples.append(sample)
            self.stop_event.wait(self.period_s)

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["timestamp"] + FIELDS)
            writer.writeheader()
            writer.writerows(self.samples)
        peak_memory = max((x["memory.used"] for x in self.samples if x["memory.used"] is not None), default=None)
        util = [x["utilization.gpu"] for x in self.samples if x["utilization.gpu"] is not None]
        return {"samples":len(self.samples), "gpu_util_mean_percent":sum(util)/len(util) if util else None,
                "gpu_memory_peak_mib":peak_memory,
                "telemetry_csv":self.path.name,
                "note":"Whole device snapshots, not isolated job usage or energy"}
