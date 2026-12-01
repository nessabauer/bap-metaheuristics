import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from instances import INSTANCES_DIR

ORIGINALS_DIR = Path(__file__).resolve().parents[1] / "data" / "original"
SOURCE = "Instances from Cordeau et al. (2005), obtained from the authors"


def read_original(text):
    rows = [[int(v) for v in row.split()]
            for row in text.splitlines() if row.strip()]
    n, m = rows[0]
    if len(rows) != 3 * m + 5:
        raise ValueError(f"{len(rows)} rows, expected {3 * m + 5}")
    times = rows[1:1 + m]
    berths = rows[1 + m:1 + 2 * m]
    arrivals = rows[1 + 2 * m]
    ends = rows[2 + 2 * m]
    return n, m, times, berths, arrivals, ends


def convert(text, original_name, sha256):
    n, m, times, berths, arrivals, ends = read_original(text)
    instance_set = "I3" if original_name.startswith("i") else "I2"
    return {
        "id": f"{instance_set}-{original_name}",
        "original_file": original_name,
        "original_sha256": sha256,
        "source": SOURCE,
        "vessels": [{"name": f"N{i + 1:02d}", "arrival": arrivals[i],
                     "original_window_end": ends[i]} for i in range(n)],
        "berths": [{"name": f"B{j + 1:02d}", "start": start, "end": end}
                   for j, (start, end, _) in enumerate(berths)],
        "p_ij": [[times[j][i] or None for j in range(m)] for i in range(n)],
    }


def main():
    written = 0
    for zip_file in ("I2.zip", "I3.zip"):
        with zipfile.ZipFile(ORIGINALS_DIR / zip_file) as package:
            for info in sorted(package.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                content = package.read(info)
                instance = convert(content.decode("ascii"),
                                   Path(info.filename).name,
                                   hashlib.sha256(content).hexdigest())
                destination = (INSTANCES_DIR / instance["id"][:2]
                               / f"{instance['id']}.json")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(instance, indent=1), encoding="utf-8")
                written += 1
    print(f"{written} instances converted in {INSTANCES_DIR}")


if __name__ == "__main__":
    main()
