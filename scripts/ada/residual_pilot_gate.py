"""Read a completed Ada pilot receipt and return its measured update time."""
import json
import math
import sys
from pathlib import Path


def measured_rate(pilot):
    receipt = json.loads((pilot / "exit.json").read_text())
    if receipt.get("code") != 0 or receipt.get("outcome", {}).get("kind") != "verified":
        raise SystemExit("Prerequisite pilot did not exit successfully")
    phase = None
    train = validation = None
    for line in (pilot / "log").read_text().splitlines():
        if not line.startswith("::orx:: "):
            continue
        record = json.loads(line.removeprefix("::orx:: "))
        phase = record.get("phase", phase)
        if phase == "train" and record.get("step") == 100:
            train = record.get("m")
        if phase == "validate" and record.get("step") == 32:
            validation = record.get("m")
    keys = ("correct_mse", "shuffled_mse", "off_mse", "shuffle_gap")
    if not validation or not all(math.isfinite(validation.get(key, math.nan)) for key in keys):
        raise SystemExit("Prerequisite pilot did not report its held-out comparison")
    if not train:
        raise SystemExit("Prerequisite pilot did not report its final training update")
    rate = train.get("seconds_per_update", math.nan)
    peak = train.get("peak_gib", math.nan)
    if not (math.isfinite(rate) and rate > 0 and math.isfinite(peak) and 0 < peak < 11):
        raise SystemExit("Prerequisite pilot did not establish throughput and memory fit")
    return rate


if __name__ == "__main__":
    print(measured_rate(Path(sys.argv[1])))
