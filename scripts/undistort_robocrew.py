"""Undistort a list of images with AnyCalib (radial:2 estimation).

Usage:
    python scripts/undistort_robocrew.py img1.jpg img2.jpg ... [--out_dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anycalib import AnyCalib
from anycalib.cameras.factory import CameraFactory


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"))
    return torch.tensor(img, dtype=torch.float32, device=device).permute(2, 0, 1) / 255


def save_image(t: torch.Tensor, path: Path) -> None:
    arr = (t.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=str)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory. Defaults to <input_parent>/anycalib_undist/")
    parser.add_argument("--cam_id", type=str, default="radial:2",
                        help="Camera model to estimate. Default: radial:2 (k1, k2).")
    parser.add_argument("--model_id", type=str, default="anycalib_dist",
                        help="AnyCalib pretrained checkpoint id.")
    parser.add_argument("--target_proj", type=str, default="perspective")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Scaling factor for the focal length in undistortion.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading AnyCalib(model_id='{args.model_id}')")
    model = AnyCalib(model_id=args.model_id).to(device)

    cam = CameraFactory.create_from_id(args.cam_id)

    img_paths = [Path(p) for p in args.images]
    out_dir = Path(args.out_dir) if args.out_dir else img_paths[0].parent / "anycalib_undist"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing outputs to {out_dir}")

    for p in img_paths:
        print(f"\n>>> {p.name}")
        im = load_image(p, device)
        out = model.predict(im, cam_id=args.cam_id)
        intr = out["intrinsics"]
        print(f"  estimated intrinsics ({args.cam_id}): {intr.cpu().numpy()}")

        undist = cam.undistort_image(
            im, intr, scale=args.scale, target_proj=args.target_proj
        )
        out_path = out_dir / f"undist_anycalib_{p.stem}.jpg"
        save_image(undist, out_path)
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
