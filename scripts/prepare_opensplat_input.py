#!/usr/bin/env python3
"""Subsample images and prepare COLMAP workspace for OpenSplat."""

import os
import shutil
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="/mnt/f/Cursor/data/MARS-LVIG/AMtown02_mono/images")
    parser.add_argument("--dst", default="/mnt/f/Cursor/opensplat/input/images")
    parser.add_argument("--step", type=int, default=5, help="Take every Nth image")
    parser.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    all_imgs = sorted([f for f in os.listdir(args.src) if f.endswith(".jpg")])
    selected = all_imgs[::args.step]
    print(f"Total images: {len(all_imgs)}, selected (step={args.step}): {len(selected)}")

    for i, fname in enumerate(selected):
        src_path = os.path.join(args.src, fname)
        dst_path = os.path.join(args.dst, fname)
        if os.path.exists(dst_path):
            continue
        if args.copy:
            shutil.copy2(src_path, dst_path)
        else:
            os.symlink(src_path, dst_path)
        if (i + 1) % 200 == 0:
            print(f"  Processed {i+1}/{len(selected)}")

    print(f"Done. {len(selected)} images in {args.dst}")


if __name__ == "__main__":
    main()
