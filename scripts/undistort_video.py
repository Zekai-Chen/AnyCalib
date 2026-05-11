"""Undistort a full video by aggregating per-frame AnyCalib estimates (median).

Workflow:
    1. Sample N frames uniformly from the video.
    2. Run AnyCalib on each sample frame -> intrinsics estimate.
    3. Robust aggregation (median across frames) -> shared intrinsics.
    4. Apply undistortion frame-by-frame on the full video.
"""
import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from anycalib import AnyCalib
from anycalib.cameras.factory import CameraFactory


def open_ffmpeg_reader(video_path: Path, w: int, h: int, hw: bool = False):
    """Spawn ffmpeg to decode a video and emit raw rgb24 frames on stdout.

    hw=True uses NVDEC (CUDA-accelerated decode); the decoded NV12 frames are
    copied back to host memory and converted to rgb24 by ffmpeg's CPU swscale.
    Note: keeping frames on the GPU (-hwaccel_output_format cuda) does not work
    here because we need rgb24 on stdout, and ffmpeg has no auto CUDA->rgb24
    converter — that combination raises "Function not implemented".
    """
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin"]
    if hw:
        cmd += ["-hwaccel", "cuda"]  # GPU decode, frames returned on host
    cmd += ["-i", str(video_path),
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-an", "-sn", "pipe:1"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 * w * h * 3)


def open_ffmpeg_writer(out_path: Path, w: int, h: int, fps: float, hw: bool = False,
                       crf: int = 18, preset: str = "fast"):
    """Spawn ffmpeg to encode raw rgb24 frames from stdin.

    hw=True uses h264_nvenc (GPU encoder).
    """
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-nostdin",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0"]
    if hw:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p"]
    cmd += [str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10 * w * h * 3)


def sample_frames(video_path: Path, n_samples: int):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_samples = min(n_samples, total)
    indices = np.linspace(0, total - 1, n_samples).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append((int(idx), frame_rgb))
    cap.release()
    return frames, total, (h, w), fps


def estimate_intrinsics(model, frames, cam_id, device):
    estimates = []
    for idx, frame_rgb in frames:
        im = torch.tensor(frame_rgb, dtype=torch.float32, device=device).permute(2, 0, 1) / 255
        out = model.predict(im, cam_id=cam_id)
        intr = out["intrinsics"].detach().cpu().numpy()
        estimates.append((idx, intr))
        print(f"  frame {idx:>5d}: {intr}")
    return estimates


def median_robust(estimates):
    arr = np.stack([e[1] for e in estimates], axis=0)  # (N, D)
    med = np.median(arr, axis=0)
    mad = np.median(np.abs(arr - med), axis=0) + 1e-6
    z = np.abs(arr - med) / mad
    keep = (z < 5.0).all(axis=1)
    print(f"\nKeeping {keep.sum()}/{len(arr)} frames after robust filter (MAD z<5)")
    if keep.sum() >= 5:
        med = np.median(arr[keep], axis=0)
    return med, arr, keep


def undistort_video(video_path, out_path, cam, intr_t, device, scale, target_proj):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    t0 = time.time()
    i = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        im = torch.tensor(frame_rgb, dtype=torch.float32, device=device).permute(2, 0, 1) / 255
        with torch.inference_mode():
            ud = cam.undistort_image(im, intr_t, scale=scale, target_proj=target_proj)
        ud_np = (ud.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        ud_bgr = cv2.cvtColor(ud_np, cv2.COLOR_RGB2BGR)
        writer.write(ud_bgr)
        i += 1
        if i % 50 == 0 or i == total:
            elapsed = time.time() - t0
            eta = elapsed / i * (total - i)
            print(f"  {i}/{total}  ({i/elapsed:.1f} fps, ETA {eta:.0f}s)")
    writer.release()
    cap.release()


@torch.inference_mode()
def precompute_undistort_map(cam, params, h, w, scale, target_proj, device, dtype=torch.float32):
    """Precompute the (1, H, W, 2) sampling grid used by grid_sample.

    Replicates anycalib BaseCamera.undistort_image's geometry block exactly,
    but in a way that only depends on intrinsics + image size (not pixel content),
    so it can be cached once and reused for every frame.
    """
    params = params.to(device=device, dtype=torch.float32)
    num_f = cam.NUM_F
    f = params[..., None, :num_f]
    c = params[..., None, num_f : num_f + 2]

    grid = cam.pixel_grid_coords(h, w, params, 0.0).reshape(-1, 2)  # (H*W, 2)
    im_n = (grid - c) / f
    r = torch.linalg.norm(im_n, dim=-1) / scale
    theta = cam.ideal_unprojection(r, target_proj)
    phi = torch.atan2(im_n[..., 1], im_n[..., 0])
    R = torch.sin(theta)
    rays = torch.stack(
        (R * torch.cos(phi), R * torch.sin(phi), torch.cos(theta)), dim=-1
    )

    if num_f == 2:
        params = params.clone()
        params[..., :2] = f.amax(dim=-1, keepdim=True)
    map_xy, _valid = cam.project(params, rays)
    map_xy = 2 * map_xy.reshape(1, h, w, 2) / map_xy.new_tensor((w, h)) - 1
    return map_xy.to(dtype)


def _largest_inner_rect_from_valid(valid):
    """Given a 2D bool valid mask (H, W), find largest axis-aligned rectangle
    fully inside the True region (i.e. no padding pixels).

    Uses a fast row-by-row "largest rectangle in histogram" reduction.
    Returns (y0, y1, x0, x1) such that valid[y0:y1, x0:x1].all() is True.
    """
    import numpy as np
    H, W = valid.shape
    # height of consecutive True column going up from each cell
    heights = np.zeros((H, W), dtype=np.int32)
    heights[0] = valid[0].astype(np.int32)
    for i in range(1, H):
        heights[i] = np.where(valid[i], heights[i-1] + 1, 0)

    best = (0, 0, 0, 0, 0)  # area, y1, h, x0, x1
    for i in range(H):
        # largest rectangle in histogram heights[i]
        h_row = heights[i]
        stack = []  # (start_idx, height)
        for j in range(W + 1):
            cur = h_row[j] if j < W else 0
            start = j
            while stack and stack[-1][1] >= cur:
                s_idx, s_h = stack.pop()
                area = s_h * (j - s_idx)
                if area > best[0]:
                    best = (area, i + 1, int(s_h), s_idx, j)
                start = s_idx
            stack.append((start, int(cur)))
    area, y1, h_rect, x0, x1 = best
    y0 = y1 - h_rect
    return y0, y1, x0, x1


def undistort_video_fast(video_path, out_path, cam, intr_t, device, scale, target_proj,
                         batch_size=16, use_fp16=True, io_backend="opencv",
                         crop_invalid=False):
    """Fast path: precompute map_xy once, batched grid_sample, optional fp16.

    io_backend:
        "opencv"  - cv2.VideoCapture / cv2.VideoWriter (CPU, single-thread). Baseline.
        "ffmpeg"  - ffmpeg subprocess pipes (libx264 software, multi-thread).
        "hwaccel" - ffmpeg with h264_cuvid decode + h264_nvenc encode (GPU).
    """
    # Probe geometry once with OpenCV (simple)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    dtype = torch.float16 if use_fp16 else torch.float32
    print(f"  [fast/{io_backend}] {w}x{h} {total} frames, dtype={dtype}, batch={batch_size}")
    map_xy = precompute_undistort_map(
        cam, intr_t, h, w, scale=scale, target_proj=target_proj,
        device=device, dtype=dtype,
    )  # (1, H, W, 2)

    # Optionally crop output to the largest inner rectangle that has only
    # valid pixels (no black/padded samples). Useful for narrow-FOV videos
    # with non-trivial k1/k2 where the sampler pulls from outside the source
    # frame at the corners.
    out_h, out_w = h, w
    crop_y0 = crop_x0 = 0
    if crop_invalid:
        mx = map_xy[0]  # (H, W, 2) in [-1, 1]
        valid = ((mx[..., 0] >= -1.0) & (mx[..., 0] <= 1.0)
                 & (mx[..., 1] >= -1.0) & (mx[..., 1] <= 1.0))
        valid_np = valid.detach().cpu().numpy()
        cov = valid_np.mean()
        if cov < 0.999:
            y0, y1, x0, x1 = _largest_inner_rect_from_valid(valid_np)
            # force even dimensions for h264
            if (y1 - y0) % 2: y1 -= 1
            if (x1 - x0) % 2: x1 -= 1
            new_h, new_w = y1 - y0, x1 - x0
            if new_h > 0 and new_w > 0 and new_h * new_w / (h * w) > 0.3:
                map_xy = map_xy[:, y0:y1, x0:x1, :].contiguous()
                out_h, out_w = new_h, new_w
                crop_y0, crop_x0 = y0, x0
                print(f"  --crop_invalid: original {w}x{h} -> cropped {out_w}x{out_h} "
                      f"(valid coverage was {cov*100:.1f}%, crop offset ({x0},{y0}))")
            else:
                print(f"  --crop_invalid: skipping crop (would shrink too much: "
                      f"{new_w}x{new_h} = {100*new_h*new_w/(h*w):.0f}% of orig)")

    map_xy_b = map_xy.expand(batch_size, out_h, out_w, 2).contiguous()
    # Fill for samples outside the source frame. 0.0 = black (matches "no data"
    # convention; consistent with cv2 BORDER_CONSTANT default). Switch to 1.0
    # only if downstream prefers white borders.
    outside = torch.tensor(0.0, device=device, dtype=dtype)

    # ---- IO backends ---------------------------------------------------------
    reader_proc = writer_proc = cap = writer = None
    frame_bytes = w * h * 3

    if io_backend == "opencv":
        cap = cv2.VideoCapture(str(video_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

        def read_one():
            ok, bgr = cap.read()
            if not ok:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        def write_rgb(rgb_np):
            writer.write(cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
    elif io_backend in ("ffmpeg", "hwaccel"):
        hw = (io_backend == "hwaccel")
        reader_proc = open_ffmpeg_reader(video_path, w, h, hw=hw)
        writer_proc = open_ffmpeg_writer(out_path, out_w, out_h, fps, hw=hw)
        rstdout = reader_proc.stdout
        wstdin = writer_proc.stdin

        def read_one():
            buf = rstdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                return None
            return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)

        def write_rgb(rgb_np):
            wstdin.write(rgb_np.tobytes())
    else:
        raise ValueError(f"unknown io_backend: {io_backend}")

    # ---- Pipeline ------------------------------------------------------------
    def flush(batch_list):
        n = len(batch_list)
        if n == 0:
            return
        batch_np = np.stack(batch_list, axis=0)  # (n, H, W, 3) uint8 RGB
        im = torch.from_numpy(batch_np).to(device, non_blocking=True)
        im = im.permute(0, 3, 1, 2).to(dtype) / 255
        grid = map_xy_b[:n]
        with torch.inference_mode():
            ud = outside + torch.nn.functional.grid_sample(
                im - outside, grid, mode="bilinear",
                padding_mode="zeros", align_corners=False,
            )
        ud = (ud.clamp(0, 1) * 255).round().to(torch.uint8)
        ud = ud.permute(0, 2, 3, 1).contiguous()
        ud_cpu = ud.cpu().numpy()
        for k in range(n):
            write_rgb(ud_cpu[k])

    t0 = time.time()
    i = 0
    batch_list = []
    while True:
        rgb = read_one()
        if rgb is None:
            break
        # need a writable copy because torch.from_numpy on a buffer-from-stdout
        # produces a non-writable array; copy() once into the batch list is fine.
        batch_list.append(rgb.copy() if not rgb.flags.writeable else rgb)
        if len(batch_list) == batch_size:
            flush(batch_list)
            i += len(batch_list)
            batch_list = []
            if i % (batch_size * 4) == 0 or i == total:
                elapsed = time.time() - t0
                eta = elapsed / i * (total - i)
                print(f"  {i}/{total}  ({i/elapsed:.1f} fps, ETA {eta:.0f}s)")
    if batch_list:
        flush(batch_list)
        i += len(batch_list)
    elapsed = time.time() - t0
    print(f"  done {i}/{total}  ({i/elapsed:.1f} fps, total {elapsed:.1f}s)")

    # cleanup
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    if writer_proc is not None:
        writer_proc.stdin.close()
        writer_proc.wait()
    if reader_proc is not None:
        reader_proc.stdout.close()
        reader_proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=str)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--n_samples", type=int, default=80)
    parser.add_argument("--cam_id", type=str, default="kb:2",
                        help="Camera model. GoPro fisheye -> 'kb:2' or 'eucm'.")
    parser.add_argument("--model_id", type=str, default="anycalib_dist")
    parser.add_argument("--target_proj", type=str, default="perspective")
    parser.add_argument("--scale", type=str, default="1.0",
                        help="Output zoom factor. Float (e.g. 1.0/1.5), or 'auto' to "
                             "compute from estimated HFoV. With 'auto' a wide-FOV source "
                             "is zoomed in just enough to push the pincushion black arcs "
                             "off the output frame, while a narrow-FOV source uses scale=1.")
    parser.add_argument("--scale_target_hfov", type=float, default=90.0,
                        help="Used only when --scale auto. Output is zoomed so the "
                             "effective HFoV after zoom is ~ this value. Default 90° is "
                             "safe because auto mode internally uses the per-frame HFoV "
                             "q75 (widest plausible) instead of the median, automatically "
                             "adding margin when estimation is noisy. Override to 85° "
                             "if you want extra safety, or 95° to keep more FOV.")
    parser.add_argument("--scale_safety", type=float, default=1.05,
                        help="Used only when --scale auto. Multiplier on the analytic "
                             "scale. 1.05 (default) adds a 5% margin so faint residual "
                             "arcs at boundary HFoVs (~94°) are eliminated. 1.0 = exact "
                             "analytic minimum (saves ~3-5% crop but may leave faint "
                             "arcs); >1.05 = even safer with extra crop.")
    parser.add_argument("--est_only", action="store_true",
                        help="Stop after estimation; do not write video.")
    parser.add_argument("--auto_skip", action="store_true",
                        help="Skip undistortion if the estimated kb:2 distortion coefficients "
                             "look like the Taylor expansion of tan() — which means anycalib is "
                             "fitting kb to an already-perspective (undistorted) image. "
                             "Triggers when either: "
                             "(k1 >= --skip_k1_strong AND k2 >= --skip_k2_thr) OR "
                             "(k1 >= --skip_k1_thr AND k2 >= --skip_k2_strong). "
                             "This dual-OR rule catches both cases where k1 is "
                             "close to the perspective Taylor signature (k1≈1/3, k2≈2/15).")
    parser.add_argument("--skip_k1_thr", type=float, default=0.20,
                        help="Weak k1 lower bound (combined with --skip_k2_strong). "
                             "Default 0.20.")
    parser.add_argument("--skip_k1_strong", type=float, default=0.35,
                        help="Strong k1 lower bound (combined with --skip_k2_thr). "
                             "Default 0.35.")
    parser.add_argument("--skip_k2_thr", type=float, default=0.05,
                        help="Weak k2 lower bound (combined with --skip_k1_strong). "
                             "Default 0.05.")
    parser.add_argument("--skip_k2_strong", type=float, default=0.15,
                        help="Strong k2 lower bound (combined with --skip_k1_thr). "
                             "Default 0.15.")
    parser.add_argument("--fast", action="store_true",
                        help="Fast path: precompute the undistort map once, "
                             "batched grid_sample, fp16. Numerically equivalent to "
                             "the default path within fp16/uint8 round-off.")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Frames per GPU batch in --fast mode. Default 16.")
    parser.add_argument("--no_fp16", action="store_true",
                        help="Disable fp16 in --fast mode (use fp32).")
    parser.add_argument("--crop_invalid", action="store_true", default=True,
                        help="Crop output video to the largest inner rectangle "
                             "with only valid pixels. Removes the narrow black "
                             "or gray border that appears for narrow-FOV videos "
                             "(no scale zoom) when the undistort map pulls from "
                             "outside the source frame. Output (w,h) becomes "
                             "smaller (typically 90-99% of original). Default ON.")
    parser.add_argument("--no_crop_invalid", dest="crop_invalid",
                        action="store_false",
                        help="Disable the auto-crop; keep original output size "
                             "with black border on invalid pixels.")
    parser.add_argument("--io", type=str, default="opencv",
                        choices=["opencv", "ffmpeg", "hwaccel"],
                        help="IO backend for --fast. opencv=baseline (single-thread CPU), "
                             "ffmpeg=libx264 multi-thread, hwaccel=NVENC/CUVID (GPU).")
    args = parser.parse_args()

    video_path = Path(args.video)
    out_path = Path(args.out) if args.out else video_path.with_name(
        video_path.stem + f"_undist_{args.cam_id.replace(':','')}.mp4"
    )
    log_path = out_path.with_suffix(".intrinsics.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Video : {video_path}")
    print(f"Out   : {out_path}")
    print(f"Cam   : {args.cam_id}  Model: {args.model_id}")

    print(f"\n[1/3] Sampling {args.n_samples} frames")
    frames, total, (h, w), fps = sample_frames(video_path, args.n_samples)
    print(f"  video: {w}x{h}  total={total}  fps={fps:.2f}  sampled={len(frames)}")

    print(f"\n[2/3] Loading AnyCalib({args.model_id}) and estimating intrinsics")
    model = AnyCalib(model_id=args.model_id).to(device)
    estimates = estimate_intrinsics(model, frames, args.cam_id, device)

    intr_med, all_arr, keep_mask = median_robust(estimates)
    print(f"\nMedian intrinsics ({args.cam_id}): {intr_med}")

    fx_w_ratio = float(intr_med[0]) / w
    hfov_deg = 2 * np.degrees(np.arctan(0.5 * w / float(intr_med[0])))
    k1_med, k2_med = float(intr_med[4]), float(intr_med[5])
    print(f"  fx/W = {fx_w_ratio:.3f}   (≈ HFoV {hfov_deg:.1f}°)")
    print(f"  k1 = {k1_med:+.3f}   k2 = {k2_med:+.3f}")
    # Dual-OR rule: either (strong k1, weak k2) OR (weak k1, strong k2)
    cond_a = (k1_med >= args.skip_k1_strong) and (k2_med >= args.skip_k2_thr)
    cond_b = (k1_med >= args.skip_k1_thr) and (k2_med >= args.skip_k2_strong)
    looks_undistorted = cond_a or cond_b
    if looks_undistorted:
        which = ("strong-k1" if cond_a else "strong-k2")
        print(f"  -> matches '{which}' rule "
              f"(matches Taylor expansion of perspective): video likely already undistorted")
    else:
        print(f"  -> k1, k2 do not match perspective Taylor signature: video likely distorted")

    # Resolve --scale: float-string or 'auto'
    scale_arg = args.scale.strip().lower()
    scale_mode = "explicit"
    hfov_safe = hfov_deg
    hfov_q75 = hfov_deg
    hfov_std = 0.0
    if scale_arg == "auto":
        scale_mode = "auto"
        # Robust hfov: use per-frame fx q25 (= hfov q75, the widest plausible),
        # so when estimation is noisy we automatically zoom more.
        # Only use kept (inlier) frames.
        fx_per_frame = np.array([est[1][0] for est in estimates], dtype=np.float64)
        if keep_mask is not None and any(keep_mask):
            fx_kept = fx_per_frame[np.array(keep_mask, dtype=bool)]
        else:
            fx_kept = fx_per_frame
        fx_q25 = float(np.percentile(fx_kept, 25))
        hfov_q75 = float(2 * np.degrees(np.arctan(0.5 * w / fx_q25)))
        hfov_std = float(np.std(2 * np.degrees(np.arctan(0.5 * w / fx_kept))))
        # Use the larger of (median, q75) so noise = more zoom, never less.
        hfov_safe = max(hfov_deg, hfov_q75)

        if hfov_safe <= args.scale_target_hfov:
            scale_value = 1.0
        else:
            tgt = args.scale_target_hfov
            scale_value = (
                args.scale_safety
                * np.tan(np.radians(hfov_safe / 2.0))
                / np.tan(np.radians(tgt / 2.0))
            )
            scale_value = float(max(scale_value, 1.0))
        print(f"  --scale auto -> scale={scale_value:.3f}")
        print(f"    HFoV med={hfov_deg:.1f}° q75={hfov_q75:.1f}° std={hfov_std:.1f}° "
              f"-> safe={hfov_safe:.1f}° -> target {args.scale_target_hfov}° "
              f"safety {args.scale_safety}")
    else:
        try:
            scale_value = float(scale_arg)
        except ValueError:
            raise SystemExit(f"--scale must be a float or 'auto', got {args.scale!r}")

    log = {
        "video": str(video_path),
        "cam_id": args.cam_id,
        "fx_over_w": fx_w_ratio,
        "hfov_deg_estimated": hfov_deg,
        "k1_median": k1_med,
        "k2_median": k2_med,
        "looks_undistorted": bool(looks_undistorted),
        "skip_k1_thr": args.skip_k1_thr,
        "skip_k2_thr": args.skip_k2_thr,
        "skip_k1_strong": args.skip_k1_strong,
        "skip_k2_strong": args.skip_k2_strong,
        "scale_mode": scale_mode,
        "scale_value": scale_value,
        "scale_target_hfov": args.scale_target_hfov if scale_mode == "auto" else None,
        "scale_safety": args.scale_safety if scale_mode == "auto" else None,
        "hfov_safe_used": hfov_safe if scale_mode == "auto" else None,
        "hfov_q75": hfov_q75 if scale_mode == "auto" else None,
        "hfov_std": hfov_std if scale_mode == "auto" else None,
        "model_id": args.model_id,
        "median_intrinsics": intr_med.tolist(),
        "per_frame": [
            {"frame": int(idx), "intrinsics": intr.tolist()}
            for idx, intr in estimates
        ],
        "kept_mask": [bool(x) for x in keep_mask],
    }
    log_path.write_text(json.dumps(log, indent=2))
    print(f"Saved intrinsics log -> {log_path}")

    if args.est_only:
        print("--est_only: stopping before video write.")
        return

    if args.auto_skip and looks_undistorted:
        print(f"\n--auto_skip: skipping undistortion. Output video NOT written.")
        print(f"Intrinsics log still saved at {log_path}")
        return

    cam = CameraFactory.create_from_id(args.cam_id)
    intr_t = torch.tensor(intr_med, dtype=torch.float32, device=device)

    print(f"\n[3/3] Undistorting all {total} frames -> {out_path}  (scale={scale_value:.3f})")
    if args.fast:
        undistort_video_fast(
            video_path, out_path, cam, intr_t, device,
            scale=scale_value, target_proj=args.target_proj,
            batch_size=args.batch_size, use_fp16=not args.no_fp16,
            io_backend=args.io,
            crop_invalid=args.crop_invalid,
        )
    else:
        undistort_video(video_path, out_path, cam, intr_t, device,
                        scale=scale_value, target_proj=args.target_proj)
    print(f"Done. Output: {out_path}")


if __name__ == "__main__":
    main()
