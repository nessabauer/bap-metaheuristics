import json
from pathlib import Path

from evaluator import Berth, Instance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BKS_PATH = PROJECT_ROOT / "data" / "cordeau" / "bks.json"
INSTANCES_DIR = PROJECT_ROOT / "data" / "cordeau" / "instances"


def load_bks(path=BKS_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    catalog = {}
    for size, values in data["I2"].items():
        n, m = map(int, size.split("x"))
        for k, bks in enumerate(values, start=1):
            catalog[f"I2-{size}-{k:02d}"] = {
                "instance_set": "I2", "vessels": n, "berths": m, "bks": bks}
    for k, bks in enumerate(data["I3"], start=1):
        catalog[f"I3-i{k:02d}"] = {
            "instance_set": "I3", "vessels": 60, "berths": 13, "bks": bks}
    return catalog


def load_instance(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    arrivals = [n["arrival"] for n in data["vessels"]]
    berths = [Berth(b["start"], b["end"]) for b in data["berths"]]
    return Instance(arrivals, berths, data["p_ij"], name=data["id"])


def list_files(directory=INSTANCES_DIR):
    return sorted(Path(directory).rglob("*.json"),
                  key=lambda p: str(p.resolve()).lower())
