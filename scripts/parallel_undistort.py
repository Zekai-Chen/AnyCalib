"""Parallel scheduler that runs undistort_video.py on a list of videos.

Each worker is a subprocess that runs the full per-video pipeline (estimation
+ optional auto_skip + undistortion). We launch up to --workers in parallel.

Workers share the same GPU (CUDA's MPS / time-slicing handles concurrent
contexts; with 16 GB / ~3 GB per worker we can comfortably run 4-5).

Examples:
    # process all videos in a directory, 4-way parallel, --io ffmpeg
    python scripts/parallel_undistort.py /path/to/dir \\
        --out_dir /path/to/out --workers 4 --io ffmpeg

    # explicit list of files
    python scripts/parallel_undistort.py video1.mp4 video2.mp4 ... \\
        --out_dir /path/to/out --workers 4
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SCRIPT = Path(__file__).parent / "undistort_video.py"


def gather_videos(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for ext in ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.mkv", "*.avi"):
                out.extend(sorted(p.glob(ext)))
        elif p.is_file():
            out.append(p)
        else:
            print(f"  warn: not found: {p}", file=sys.stderr)
    # dedupe while preserving order
    seen = set()
    deduped = []
    for f in out:
        rp = f.resolve()
        if rp not in seen:
            seen.add(rp)
            deduped.append(f)
    return deduped


def worker(video, out_dir, args_dict, log_dir):
    """Run the per-video script as a subprocess. Returns (video, ok, dt, summary)."""
    video = Path(video)
    out_dir = Path(out_dir)
    out_path = out_dir / f"{video.stem}_undist_kb2.mp4"
    if out_path.exists() and not args_dict.get("overwrite"):
        return (str(video), True, 0.0, "skipped (exists)")

    cmd = [
        sys.executable, str(SCRIPT), str(video),
        "--cam_id", args_dict["cam_id"],
        "--model_id", args_dict["model_id"],
        "--n_samples", str(args_dict["n_samples"]),
        "--fast", "--batch_size", str(args_dict["batch_size"]),
        "--io", args_dict["io"],
        "--scale", str(args_dict.get("scale", "auto")),
        "--scale_target_hfov", str(args_dict.get("scale_target_hfov", 90.0)),
        "--scale_safety", str(args_dict.get("scale_safety", 1.05)),
        "--out", str(out_path),
    ]
    if args_dict.get("auto_skip"):
        cmd.append("--auto_skip")
    if args_dict.get("no_fp16"):
        cmd.append("--no_fp16")
    if args_dict.get("crop_invalid"):
        cmd.append("--crop_invalid")
    for k in ("skip_k1_thr", "skip_k1_strong", "skip_k2_thr", "skip_k2_strong"):
        v = args_dict.get(k)
        if v is not None:
            cmd.extend([f"--{k}", str(v)])

    log_path = Path(log_dir) / f"{video.stem}.log"
    t0 = time.time()
    timeout_s = args_dict.get("per_video_timeout", 600)
    with open(log_path, "w") as lf:
        lf.write("CMD: " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
        lf.flush()
        try:
            res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 timeout=timeout_s)
        except subprocess.TimeoutExpired:
            lf.write(f"\n\n!!! TIMEOUT after {timeout_s}s !!!\n")
            dt = time.time() - t0
            return (str(video), False, dt, f"TIMEOUT after {timeout_s}s")
    dt = time.time() - t0

    # extract verdict + last fps line from log
    summary = "(no summary)"
    try:
        text = log_path.read_text()
        verdict = ""
        last_fps = ""
        for line in text.splitlines():
            if "video likely" in line:
                verdict = line.strip()
            if "fps, total" in line or "skipping undistortion" in line:
                last_fps = line.strip()
        summary = f"{verdict} | {last_fps}"
    except Exception:
        pass

    return (str(video), res.returncode == 0, dt, summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+",
                    help="Video files or directories")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=4,
                    help="Concurrent video processes. Default 4 (fits 16 GB GPU).")
    ap.add_argument("--cam_id", default="kb:2")
    ap.add_argument("--model_id", default="anycalib_dist")
    ap.add_argument("--n_samples", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--io", default="ffmpeg",
                    choices=["opencv", "ffmpeg", "hwaccel"],
                    help="IO backend used by each worker. Default ffmpeg.")
    ap.add_argument("--auto_skip", action="store_true", default=True,
                    help="Skip videos detected as already undistorted (default ON).")
    ap.add_argument("--no_auto_skip", dest="auto_skip", action="store_false")
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--scale", type=str, default="auto",
                    help="Output zoom. Float or 'auto'. Default auto.")
    ap.add_argument("--scale_target_hfov", type=float, default=90.0)
    ap.add_argument("--scale_safety", type=float, default=1.05)
    ap.add_argument("--skip_k1_thr", type=float, default=None)
    ap.add_argument("--skip_k1_strong", type=float, default=None)
    ap.add_argument("--skip_k2_thr", type=float, default=None)
    ap.add_argument("--skip_k2_strong", type=float, default=None)
    ap.add_argument("--crop_invalid", action="store_true", default=True,
                    help="Pass --crop_invalid to per-video script; trims off "
                         "any border with padded/black pixels. Output (w,h) "
                         "may shrink ~5-10%. Default ON.")
    ap.add_argument("--no_crop_invalid", dest="crop_invalid",
                    action="store_false")
    ap.add_argument("--per_video_timeout", type=int, default=1800,
                    help="Per-video subprocess timeout (seconds). Default 1800 (30 min). "
                         "Rule of thumb: 1080p30 -> ~100fps in fast mode, so 30 min "
                         "video ~9 min in single-worker, ~20-25 min under 4-worker GPU "
                         "contention. Tune to ~2x expected longest video duration. "
                         "If a video stalls (e.g. moov-at-end mp4 fetched via "
                         "presigned URL), the worker is killed and the video is "
                         "marked FAIL so the batch keeps going.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--log_dir", default=None,
                    help="Where to write per-video logs. Default <out_dir>/logs.")
    args = ap.parse_args()

    videos = gather_videos(args.paths)
    if not videos:
        print("No videos found.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"Videos    : {len(videos)}")
    print(f"Out       : {out_dir}")
    print(f"Logs      : {log_dir}")
    print(f"Workers   : {args.workers}")
    print(f"IO backend: {args.io}")
    print(f"Cam       : {args.cam_id}  Model: {args.model_id}")
    print()
    for i, v in enumerate(videos, 1):
        print(f"  [{i:3d}] {v.name}")
    print()

    args_dict = dict(
        cam_id=args.cam_id, model_id=args.model_id,
        n_samples=args.n_samples, batch_size=args.batch_size,
        io=args.io, auto_skip=args.auto_skip,
        no_fp16=args.no_fp16, overwrite=args.overwrite,
        scale=args.scale,
        scale_target_hfov=args.scale_target_hfov,
        scale_safety=args.scale_safety,
        crop_invalid=args.crop_invalid,
        skip_k1_thr=args.skip_k1_thr,
        skip_k1_strong=args.skip_k1_strong,
        skip_k2_thr=args.skip_k2_thr,
        skip_k2_strong=args.skip_k2_strong,
        per_video_timeout=args.per_video_timeout,
    )

    t0 = time.time()
    done = 0
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, v, out_dir, args_dict, log_dir) for v in videos]
        for fut in as_completed(futs):
            video, ok, dt, summary = fut.result()
            done += 1
            status = "OK" if ok else "FAIL"
            print(f"[{done}/{len(videos)} {status}] {Path(video).name}  "
                  f"({dt:.1f}s)  {summary}")
            results.append((video, ok, dt, summary))

    total = time.time() - t0
    n_ok = sum(1 for _, ok, _, _ in results if ok)
    print()
    print(f"=== ALL DONE in {total:.1f}s ===")
    print(f"  succeeded: {n_ok}/{len(videos)}")
    if videos:
        avg = sum(dt for _, _, dt, _ in results) / len(results)
        print(f"  avg per-video time: {avg:.1f}s")
        print(f"  effective speedup vs serial: x{(avg * len(videos)) / total:.2f}")


if __name__ == "__main__":
    main()
