# Video Undistortion Pipeline — Reproduce Guide

End-to-end pipeline that estimates camera intrinsics from a video using
[AnyCalib](https://github.com/javrtg/AnyCalib) and writes the undistorted
video back to disk. Designed for hand-pose / dataset preparation workflows
where vendor-uploaded videos have heterogeneous lens distortion (GoPro
fisheye, action-cam wide, iPhone-already-rectified, …).

This guide covers:

1. [What's in here](#1-whats-in-here)
2. [Setup](#2-setup)
3. [Quick start](#3-quick-start--single-video)
4. [Batch processing](#4-batch-processing)
5. [Key behaviors / tuning knobs](#5-key-behaviors)
6. [Outputs](#6-outputs)
7. [Performance reference](#7-performance-reference)
8. [Troubleshooting / known issues](#8-troubleshooting)

---

## 1. What's in here

```
scripts/
├── undistort_video.py     # core: estimate intrinsics + write undistorted video for ONE video
├── parallel_undistort.py  # scheduler: run undistort_video.py over many videos in parallel
├── bench_io.py            # micro-benchmark of opencv/ffmpeg/hwaccel decode+encode
├── run_pipeline.sh        # example pipeline (hardcoded paths from initial experiments)
└── REPRODUCE.md           # this file
```

The two scripts you actually need are **`undistort_video.py`** (single video)
and **`parallel_undistort.py`** (many videos).

---

## 2. Setup

### 2.1 Clone

```bash
git clone https://github.com/Zekai-Chen/AnyCalib.git
cd AnyCalib
```

### 2.2 Conda environment

```bash
# 1. create env from upstream-provided requirements
conda create -n anycalib python=3.10 -y
conda activate anycalib

# 2. install pytorch (CUDA 12.x build assumed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. install AnyCalib + deps
pip install -e .
pip install opencv-python pillow numpy

# 4. ffmpeg (system package; needed for video IO)
sudo apt-get install -y ffmpeg   # Ubuntu / Debian
# OR
conda install -c conda-forge ffmpeg
```

### 2.3 Download AnyCalib weights

Per upstream README: weights are auto-downloaded from HuggingFace on first
run, cached under `~/.cache/torch/hub/checkpoints/`. No manual step required
as long as the host has internet access during the first invocation.

### 2.4 Sanity check

```bash
python scripts/undistort_video.py --help
```

Should print the full arg list (look for `--scale auto`, `--auto_skip`,
`--crop_invalid`, `--scale_target_hfov`, `--scale_safety`, etc.).

---

## 3. Quick start — single video

```bash
python scripts/undistort_video.py /path/to/input.mp4 \
    --out /path/to/output_undist.mp4 \
    --cam_id kb:2 \
    --fast --io ffmpeg \
    --scale auto --auto_skip
```

Defaults that you usually do **not** need to override:

| Flag | Default | Meaning |
|---|---|---|
| `--cam_id` | `kb:2` | Kannala-Brandt fisheye with 2 distortion coeffs. Robust on GoPro/action cams. |
| `--model_id` | `anycalib_dist` | AnyCalib variant for distorted images. |
| `--n_samples` | `80` | Frames sampled to estimate intrinsics (median across these). |
| `--batch_size` | `16` | Frames per GPU batch in `--fast` mode. |
| `--fast` | (set) | Precompute the undistort map once; fp16 grid_sample. |
| `--io` | `opencv` | Backend. Use `ffmpeg` for parallel runs (multi-thread x264). |
| `--scale` | `1.0` (float) or `auto` | `auto` = compute output zoom so wide-FOV sources don't leave the pincushion arc visible (see §5.1). |
| `--auto_skip` | off | If on, videos that look already-undistorted are detected and the mp4 is NOT written (only intrinsics.json). |
| `--crop_invalid` | **on** (default) | After undistortion, crop the output to the largest inner rectangle with no padded pixels. Removes black/gray borders. Disable with `--no_crop_invalid`. |

### What you get

For input `foo.mp4`:

```
foo_undist_kb2.mp4              # undistorted video (skipped iff --auto_skip and it looked already-rectified)
foo_undist_kb2.intrinsics.json  # estimated intrinsics + every per-frame sample + scale used + skip decision
```

### Example: only estimate, don't write a video

```bash
python scripts/undistort_video.py input.mp4 \
    --cam_id kb:2 --est_only --n_samples 60 --fast --batch_size 16
```

Writes only the `.intrinsics.json` (useful for sweeping params or just
inspecting estimates).

---

## 4. Batch processing

`parallel_undistort.py` is a `ProcessPoolExecutor` over `undistort_video.py`,
intended to run 4 workers on a 16 GB GPU. Single-worker GPU mem peaks
around 3 GB during undistortion; with 4 workers it reaches ~11 GB.

```bash
python scripts/parallel_undistort.py \
    /path/to/videos_or_directories \
    --out_dir /path/to/output \
    --workers 4 \
    --io ffmpeg \
    --scale auto \
    --auto_skip
```

You can pass multiple paths (files **or** directories — directories are
recursively scanned for `.mp4 / .mov / .MP4 / .MOV / .mkv / .avi`).

Important arguments (any of these override the per-video script defaults):

| Flag | Default | Meaning |
|---|---|---|
| `--workers` | 4 | Concurrent video pipelines. Increase if GPU has > 16 GB. |
| `--io` | `ffmpeg` | Faster than `opencv` because writes use multi-thread libx264. `hwaccel` for NVENC encode. |
| `--scale` | `auto` | Auto-zoom for wide-FOV sources (see §5.1). |
| `--auto_skip` | on | Skip videos that look already-undistorted. |
| `--crop_invalid` | on | Crop off invalid border pixels. |
| `--per_video_timeout` | 1800 (30 min) | Hard timeout per video; a stuck video is killed and marked FAIL, the batch continues. |

### Outputs

```
<out_dir>/
├── foo_undist_kb2.mp4                # one per video that was undistorted
├── foo_undist_kb2.intrinsics.json    # one per video (even auto-skipped ones)
└── logs/
    └── foo.log                        # full stdout/stderr of each per-video subprocess
```

After the batch finishes, `parallel_undistort.py` prints:

```
=== ALL DONE in 1624.2s ===
  succeeded: 120/120
  avg per-video time: 53.9s
  effective speedup vs serial: x3.98
```

---

## 5. Key behaviors

### 5.1 `--scale auto` (default for batch)

Wide-FOV fisheye sources (HFoV > ~85°) when projected back to a perspective
plane leave a **pincushion arc** at the top/bottom of the output frame
(a curved black region where pixels would have to come from outside the
sensor). The fix is to zoom the output crop until the arc is pushed past
the frame edge.

`--scale auto` does this automatically:

1. Estimate the median per-frame HFoV.
2. Take the q75 of per-frame HFoV (`hfov_safe`) so noisy estimates produce
   a safer (larger) zoom.
3. `scale = safety * tan(hfov_safe/2) / tan(target_hfov/2)`,
   clamped to ≥ 1.0.

Knobs:

| Flag | Default | Effect |
|---|---|---|
| `--scale_target_hfov` | 90.0 | Output effective HFoV after zoom. Lower = safer / more crop; higher = wider / may leave faint arcs at ~94° sources. |
| `--scale_safety` | 1.05 | Multiplier on analytic scale; 1.05 was empirically chosen to clear borderline 94° HFoV sources. |

Approximate crop introduced by the default at various source HFoVs:

| Source HFoV | scale | Output FOV | Crop |
|---|---|---|---|
| ≤ 85° | 1.00 | 100% | 0% |
| 94° | ~1.19 | 90° | ~12% |
| 100° | ~1.27 | 90° | ~16% |
| 109° | ~1.47 | 90° | ~19% |

For sources that AnyCalib detects as already-undistorted (large positive
k1 and k2 simultaneously), `--auto_skip` short-circuits the whole thing
and `scale` is irrelevant.

### 5.2 `--auto_skip` (default for batch)

AnyCalib fitting a Kannala-Brandt model to an **already-undistorted**
(perspective) image converges to the *Taylor expansion* of `tan()`,
roughly `k1 ≈ 1/3`, `k2 ≈ 2/15`. We use a **dual-OR rule** to detect
this and skip undistortion (writes only the json):

```
looks_undistorted =
    (k1 >= --skip_k1_strong  AND  k2 >= --skip_k2_thr)     # "strong-k1" branch
  OR
    (k1 >= --skip_k1_thr     AND  k2 >= --skip_k2_strong)  # "strong-k2" branch
```

Defaults: `k1_thr=0.20  k1_strong=0.35  k2_thr=0.05  k2_strong=0.15`.

This catches:

- iPhone / DJI Action 4 already-rectified ⇒ both k1 and k2 close to Taylor signature ⇒ skipped.
- True wide-FOV fisheye ⇒ k2 is small or negative ⇒ undistorted.
- Borderline narrow-FOV with mild residual distortion (k1≈0.3, k2≈0.1) ⇒ undistorted (won't trigger either branch).

### 5.3 `--crop_invalid` (default ON)

When the undistort map pulls samples from **outside** the source frame, the
result is filled with a constant (we use black, `0.0`). For wide-FOV
sources combined with `--scale auto`, this only happens at the top/bottom
center → typically already invisible after the auto-scale zoom. But for
**narrow-FOV** sources (HFoV < 85°, where scale = 1.0) with a non-trivial
k1, the four corners receive padded pixels and produce a faint black/gray
border.

`--crop_invalid` finds the largest axis-aligned rectangle inside the valid
region of the warp map and crops the output to that rectangle. The output
resolution becomes smaller (typically 90-99% of original). Disable with
`--no_crop_invalid` if your downstream pipeline requires the original
(width, height).

### 5.4 Distortion model

We use **`kb:2`** (Kannala-Brandt with 2 distortion coefficients k1, k2).
This is what AnyCalib provides for fisheye-style cameras and it covers
everything we've encountered (GoPro 11/12, DJI Action 4, iPhone wide,
common action cams, etc.). For a different camera class (e.g., catadioptric)
use `--cam_id eucm` or other AnyCalib-supported IDs.

---

## 6. Outputs

For each input `foo.mp4`:

### 6.1 `foo_undist_kb2.mp4` (only if NOT auto-skipped)

H.264 / libx264 mp4 with `--movflags +faststart`, original fps. Resolution
may be smaller than the input if `--crop_invalid` triggered.

### 6.2 `foo_undist_kb2.intrinsics.json`

Top-level fields:

```jsonc
{
  "video": "/path/to/foo.mp4",
  "cam_id": "kb:2",
  "fx_over_w": 0.466,          // focal length / image width — proxy for FOV
  "hfov_deg_estimated": 94.0,  // horizontal FOV at the estimated focal
  "k1_median": -0.027,
  "k2_median":  0.021,
  "looks_undistorted": false,  // dual-OR rule output
  "skip_k1_thr": 0.20,
  "skip_k1_strong": 0.35,
  "skip_k2_thr": 0.05,
  "skip_k2_strong": 0.15,

  "scale_mode": "auto",        // "auto" or "explicit"
  "scale_value": 1.186,        // the zoom actually applied
  "scale_target_hfov": 90.0,
  "scale_safety": 1.05,
  "hfov_safe_used": 96.9,      // max(median, q75)
  "hfov_q75": 96.9,
  "hfov_std": 3.4,

  "model_id": "anycalib_dist",
  "median_intrinsics": [fx, fy, cx, cy, k1, k2],

  "per_frame": [
    {"frame": 0, "intrinsics": [fx, fy, cx, cy, k1, k2]},
    ...
  ],
  "kept_mask": [true, true, false, ...]   // robust-median inlier mask
}
```

Even auto-skipped videos produce the json — it's the source of truth for
"did we look at this video, and what did we see."

### 6.3 `logs/foo.log`

Full stdout + stderr of the per-video subprocess. Inspect this when a video
is flagged FAIL by `parallel_undistort.py`.

---

## 7. Performance reference

Measured on a single 16 GB GPU, 20-core machine, with 240 input videos
(each trimmed to 30 s, 1920×1080 mostly, mixed bitrates 5-30 Mbps):

| Workers | Wall clock | Per-video avg | Speedup vs serial |
|---|---|---|---|
| 4       | **50.7 min** | 12.7 s | ~3.98x |

GPU memory: ~3 GB per worker during the undistort phase, ~11 GB total
peak at 4-way concurrency. CPU load: ~30/20 on a 20-core machine,
i.e. the host is also saturated (ffmpeg decode is the second bottleneck).

For larger batches (e.g. 6,000 videos), expect roughly:

```
6000 videos * 12.7 s/video / 4 workers ≈ 5.3 hours (single-GPU host)
```

Scale linearly with more GPUs by running parallel batches.

---

## 8. Troubleshooting

### 8.1 ffmpeg stalls on a video, never produces output

Cause: the input mp4 has `moov` atom at the end of the file (no
`+faststart`), and ffmpeg is reading from a presigned URL that doesn't
support efficient HTTP range seeks. The decoder has to fetch the entire
file before it can find the `moov`, which can stall indefinitely on slow
links.

Fix: download the file to local disk first, then run the script on the
local path. The `parallel_undistort.py` `--per_video_timeout` (default
30 min) will kill these and continue the batch; affected videos can be
retried locally after download.

### 8.2 Output has a thin gray border

You ran with `--no_crop_invalid`. The default behavior should remove it;
the gray pixels are bilinear interpolation against the (black=0) padding
fill near the valid/invalid boundary. Either re-enable `--crop_invalid`
or accept that the outer 1-2px of the output is invalid.

### 8.3 An already-undistorted video was nevertheless re-undistorted

The dual-OR `--auto_skip` rule misclassified it. Check `k1_median` and
`k2_median` in the intrinsics json — these are the discriminators. If
your camera class has a Taylor signature that falls between the two
branches (e.g. `k1=0.30, k2=0.07`), tighten the strong thresholds:

```
--skip_k1_strong 0.30  --skip_k2_thr 0.05
```

Tighter rules trade a few correctly-skipped videos for fewer correctly-
processed ones; tune on a held-out validation set.

### 8.4 GPU OOM at 4 workers

Drop to 2 workers (`--workers 2`). Each worker uses ~3 GB; with 16 GB
GPU you have headroom for 4, but other GPU users on the same host eat
into that.

### 8.5 A specific video produces FAIL in the batch summary

Read `<out_dir>/logs/<video_stem>.log` — the full per-video stdout is
there. Common causes:

- Source mp4 is corrupted (ffprobe errors at the very top of the log).
- Source file doesn't exist (presigned URL expired / object deleted).
- Per-video timeout hit (last line: `!!! TIMEOUT after 1800s !!!`).

You can re-run the single failure with `undistort_video.py` directly,
passing whatever flags surfaced the issue.
