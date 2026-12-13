"""VisualOcean V6.0 — Dual-GPU Unattended End-to-End Pipeline Orchestrator for B1pro Family.

Runs sequentially with full crash-safe resume support:
  Stage 1: Reconstruct V6 3D+Entity+Normal+PBR cache for all 41,830 B1 images
           (supports Dual-GPU parallel split across GPU 0 RTX 4070 Ti + GPU 1 RTX 3060 Ti!)
  Stage 2: Grow clean-slate `B1pro` + feed `B1protestSpecial` & `B1protestSpecial1` (`train_b1pro_family.py`)
  Stage 3: Full integrity, portability (<100 MB, zero SQLite/images) & 3-arm audit (`verify_b1pro_family.py`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ALPHA11_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
PYTHON = sys.executable


def _run(step_name: str, args: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n==================== [{step_name}] ====================", flush=True)
    t0 = perf_counter()
    res = subprocess.run([PYTHON, *args], cwd=str(ALPHA11_ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"[FAILED] {step_name} exited with code {res.returncode}")
    print(f"==================== [{step_name} DONE in {(perf_counter()-t0)/60:.1f} min] ====================", flush=True)


def _run_dual_gpu_cache(split_idx: int, gpu0_bs: int, gpu1_bs: int) -> None:
    print(
        f"\n==================== [STAGE 1: DUAL-GPU RECONSTRUCT 41,830 IMAGES (split={split_idx})] ====================",
        flush=True,
    )
    t0 = perf_counter()
    script = str(ALPHA11_ROOT / "v6" / "reconstruct_b1_cache.py")

    env0 = os.environ.copy()
    env0["CUDA_VISIBLE_DEVICES"] = "0"
    cmd0 = [
        PYTHON, script,
        "--batch-size", str(gpu0_bs),
        "--shard-size", "500",
        "--marigold-res", "384",
        "--sparse-grid", "8",
        "--max-entities", "32",
        "--start-idx", "0",
        "--end-idx", str(split_idx),
        "--shard-offset", "0",
        "--tag", "GPU0-4070Ti",
    ]

    env1 = os.environ.copy()
    env1["CUDA_VISIBLE_DEVICES"] = "1"
    cmd1 = [
        PYTHON, script,
        "--batch-size", str(gpu1_bs),
        "--shard-size", "500",
        "--marigold-res", "384",
        "--sparse-grid", "8",
        "--max-entities", "32",
        "--start-idx", str(split_idx),
        "--end-idx", "41830",
        "--shard-offset", "5000",
        "--tag", "GPU1-3060Ti",
    ]

    p0 = subprocess.Popen(cmd0, cwd=str(ALPHA11_ROOT), env=env0)
    p1 = subprocess.Popen(cmd1, cwd=str(ALPHA11_ROOT), env=env1)
    rc0 = p0.wait()
    rc1 = p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise SystemExit(f"[FAILED] Dual-GPU cache extraction failed: GPU0 rc={rc0}, GPU1 rc={rc1}")
    print(f"==================== [STAGE 1 DUAL-GPU DONE in {(perf_counter()-t0)/60:.1f} min] ====================", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual-gpu", action="store_true", help="Split remaining images across GPU 0 and GPU 1")
    parser.add_argument("--split-idx", type=int, default=31500, help="Manifest index dividing GPU0 [0:split] and GPU1 [split:end]")
    parser.add_argument("--gpu0-bs", type=int, default=8)
    parser.add_argument("--gpu1-bs", type=int, default=2)
    args = parser.parse_args()

    if args.dual_gpu:
        _run_dual_gpu_cache(args.split_idx, args.gpu0_bs, args.gpu1_bs)
    else:
        _run(
            "STAGE 1: RECONSTRUCT B1 41,830 V6 3D+ENTITY+NORMAL+PBR CACHE",
            [
                str(ALPHA11_ROOT / "v6" / "reconstruct_b1_cache.py"),
                "--batch-size", str(args.gpu0_bs),
                "--shard-size", "500",
                "--marigold-res", "384",
                "--sparse-grid", "8",
                "--max-entities", "32",
            ],
        )

    env_gpu0 = os.environ.copy()
    env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"
    _run(
        "STAGE 2: BUILD B1pro + B1protestSpecial + B1protestSpecial1",
        [
            str(ALPHA11_ROOT / "v6" / "train_b1pro_family.py"),
            "--stage", "all",
            "--b1pro-steps", "420",
            "--special-steps", "120",
            "--batch-size", "64",
        ],
        env=env_gpu0,
    )
    _run(
        "STAGE 3: VERIFY PORTABILITY, L3 INTEGRITY & 3-ARM BLUEPRINTS",
        [str(ALPHA11_ROOT / "v6" / "verify_b1pro_family.py")],
        env=env_gpu0,
    )
    print("\n[ALL V6 B1pro FAMILY DELIVERABLES COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
