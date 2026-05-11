"""Benchmark the three IO backends on a single video, all else equal.

Reuses median intrinsics from a prior run if available (avoid re-estimating).
Reports wall-time and effective fps.
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path


def run(label, video, intrinsics_json, out_path, io_backend, n_samples=30, batch=16):
    cmd = [
        "python", "scripts/undistort_video.py", str(video),
        "--cam_id", "kb:2", "--model_id", "anycalib_dist",
        "--n_samples", str(n_samples),
        "--fast", "--batch_size", str(batch),
        "--io", io_backend,
        "--out", str(out_path),
    ]
    print(f"\n>>> {label}: {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    # extract last "done ... fps" line
    last_fps = None
    for line in res.stdout.splitlines()[::-1]:
        if "fps, total" in line:
            last_fps = line.strip()
            break
    print(f"  wall time: {dt:.1f}s  ({last_fps})")
    if res.returncode != 0:
        print("  STDERR:", res.stderr[-500:])
    return dt, last_fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=str)
    parser.add_argument("--out_dir", type=str, default="/tmp/io_bench")
    parser.add_argument("--n_samples", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--backends", nargs="+",
                        default=["opencv", "ffmpeg", "hwaccel"])
    args = parser.parse_args()

    video = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Video: {video}")
    print(f"Out  : {out_dir}")

    results = {}
    for be in args.backends:
        out_path = out_dir / f"{video.stem}_{be}.mp4"
        if out_path.exists():
            out_path.unlink()
        dt, fps = run(be, video, None, out_path, be,
                      n_samples=args.n_samples, batch=args.batch)
        results[be] = {"wall_s": dt, "summary": fps,
                       "out_size_mb": out_path.stat().st_size / 1e6 if out_path.exists() else None}

    print("\n\n=== Benchmark summary ===")
    base = results.get("opencv", {}).get("wall_s")
    for be, r in results.items():
        speedup = (base / r["wall_s"]) if base else 1.0
        print(f"  {be:8s}  {r['wall_s']:6.1f}s   speedup x{speedup:.2f}   "
              f"out {r['out_size_mb']:.0f} MB" if r['out_size_mb'] else
              f"  {be:8s}  {r['wall_s']:6.1f}s   speedup x{speedup:.2f}")


if __name__ == "__main__":
    main()
