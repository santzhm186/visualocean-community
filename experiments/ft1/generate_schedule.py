"""Generate deterministic interleaved schedules for FT-1 Phase 1 (pilot) and Phase 2 (main)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

OUT_DIR = Path(r"E:\忆海\visualocean-release\experiments\ft1")
SEED = 20261214


def main() -> None:
    rng = random.Random(SEED)

    # Phase 1 Pilot: T3 x 4 arms x 1 (shuffled order)
    pilot_arms = ["OFF", "FIX", "B1", "G7"]
    rng.shuffle(pilot_arms)
    with (OUT_DIR / "pilot_schedule.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "phase", "task_id", "arm", "rep"])
        for idx, arm in enumerate(pilot_arms, 1):
            w.writerow([f"p{idx:03d}", "phase1_pilot", "T3", arm, 1])

    # Phase 2 Main: 6 tasks x 4 arms x 3 reps = 72, interleaved by rep block + T7 x 2 arms x 3 reps = 6
    main_rows = []
    for rep in (1, 2, 3):
        block = []
        for tid in ("T1", "T2", "T3", "T4", "T5", "T6"):
            for arm in ("OFF", "FIX", "B1", "G7"):
                block.append((tid, arm, rep))
        for arm in ("OFF", "B1"):
            block.append(("T7", arm, rep))
        rng.shuffle(block)
        main_rows.extend(block)

    with (OUT_DIR / "schedule.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "phase", "task_id", "arm", "rep"])
        for idx, (tid, arm, rep) in enumerate(main_rows, 1):
            w.writerow([f"r{idx:03d}", "phase2_main", tid, arm, rep])

    print(f"Generated pilot_schedule.csv (4 runs: {pilot_arms}) and schedule.csv ({len(main_rows)} runs, seed={SEED})")


if __name__ == "__main__":
    main()
