#!/usr/bin/env python3
"""
Convert ORB-SLAM3 TUM trajectory + images to COLMAP text format for OpenSplat.

COLMAP text format requires:
  sparse/0/cameras.txt  - camera intrinsics
  sparse/0/images.txt   - per-image pose (world-to-camera)
  sparse/0/points3D.txt - 3D points (can be empty)
  images/               - the actual image files

TUM format: timestamp tx ty tz qx qy qz qw  (camera-to-world transform)
COLMAP images.txt: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
  - pose is world-to-camera (inverse of TUM)
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path


def quat_inverse(q):
    """Invert a quaternion [qx, qy, qz, qw] (rotation only)."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_to_rotmat(q):
    """Convert quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    qx, qy, qz, qw = q
    return np.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)]
    ])


def invert_pose(tx, ty, tz, qx, qy, qz, qw):
    """
    Convert camera-to-world (TUM) to world-to-camera (COLMAP).
    Returns (qw, qx, qy, qz, tx, ty, tz) in COLMAP convention.
    """
    R_cw = quat_to_rotmat([qx, qy, qz, qw])  # cam-to-world rotation
    t_cw = np.array([tx, ty, tz])              # cam-to-world translation

    # Invert: world-to-camera
    R_wc = R_cw.T
    t_wc = -R_wc @ t_cw

    # Convert rotation matrix back to quaternion
    # Using Shepperd's method
    tr = np.trace(R_wc)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        qw_out = 0.25 / s
        qx_out = (R_wc[2, 1] - R_wc[1, 2]) * s
        qy_out = (R_wc[0, 2] - R_wc[2, 0]) * s
        qz_out = (R_wc[1, 0] - R_wc[0, 1]) * s
    elif R_wc[0, 0] > R_wc[1, 1] and R_wc[0, 0] > R_wc[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R_wc[0, 0] - R_wc[1, 1] - R_wc[2, 2])
        qw_out = (R_wc[2, 1] - R_wc[1, 2]) / s
        qx_out = 0.25 * s
        qy_out = (R_wc[0, 1] + R_wc[1, 0]) / s
        qz_out = (R_wc[0, 2] + R_wc[2, 0]) / s
    elif R_wc[1, 1] > R_wc[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R_wc[1, 1] - R_wc[0, 0] - R_wc[2, 2])
        qw_out = (R_wc[0, 2] - R_wc[2, 0]) / s
        qx_out = (R_wc[0, 1] + R_wc[1, 0]) / s
        qy_out = 0.25 * s
        qz_out = (R_wc[1, 2] + R_wc[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R_wc[2, 2] - R_wc[0, 0] - R_wc[1, 1])
        qw_out = (R_wc[1, 0] - R_wc[0, 1]) / s
        qx_out = (R_wc[0, 2] + R_wc[2, 0]) / s
        qy_out = (R_wc[1, 2] + R_wc[2, 1]) / s
        qz_out = 0.25 * s

    return qw_out, qx_out, qy_out, qz_out, t_wc[0], t_wc[1], t_wc[2]


def main():
    parser = argparse.ArgumentParser(description="Convert TUM trajectory to COLMAP text format")
    parser.add_argument("--traj", required=True, help="Path to CameraTrajectory.txt (TUM format)")
    parser.add_argument("--images-dir", required=True, help="Path to directory with images")
    parser.add_argument("--output-dir", required=True, help="Output COLMAP project directory")
    parser.add_argument("--fx", type=float, default=1444.43)
    parser.add_argument("--fy", type=float, default=1444.34)
    parser.add_argument("--cx", type=float, default=1179.50)
    parser.add_argument("--cy", type=float, default=1044.90)
    parser.add_argument("--width", type=int, default=2448)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--step", type=int, default=10,
                        help="Take every Nth frame from trajectory")
    args = parser.parse_args()

    # Read TUM trajectory
    poses = []
    with open(args.traj, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 8:
                continue
            ts = parts[0]
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            poses.append((ts, tx, ty, tz, qx, qy, qz, qw))

    print(f"Read {len(poses)} poses from trajectory")

    # Get available images
    available_images = set(os.listdir(args.images_dir))
    print(f"Available images: {len(available_images)}")

    # Match poses to images (by timestamp)
    matched = []
    for ts, tx, ty, tz, qx, qy, qz, qw in poses:
        img_name = f"{ts}.jpg"
        if img_name in available_images:
            matched.append((img_name, tx, ty, tz, qx, qy, qz, qw))

    print(f"Matched pose-image pairs: {len(matched)}")

    # Subsample
    selected = matched[::args.step]
    print(f"Selected (step={args.step}): {len(selected)}")

    if len(selected) < 10:
        print("ERROR: Too few matched images. Check timestamp format.")
        sys.exit(1)

    # Create output structure
    sparse_dir = os.path.join(args.output_dir, "sparse", "0")
    images_out = os.path.join(args.output_dir, "images")
    os.makedirs(sparse_dir, exist_ok=True)
    os.makedirs(images_out, exist_ok=True)

    # Write cameras.txt
    # CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
    # PINHOLE: fx fy cx cy
    cameras_path = os.path.join(sparse_dir, "cameras.txt")
    with open(cameras_path, 'w') as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {args.width} {args.height} {args.fx} {args.fy} {args.cx} {args.cy}\n")

    print(f"Wrote {cameras_path}")

    # Write images.txt
    # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
    # (followed by empty line for 2D points, which we leave empty)
    images_path = os.path.join(sparse_dir, "images.txt")
    with open(images_path, 'w') as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(selected)}\n")

        for idx, (img_name, tx, ty, tz, qx, qy, qz, qw) in enumerate(selected, 1):
            # Convert TUM (camera-to-world) to COLMAP (world-to-camera)
            qw_c, qx_c, qy_c, qz_c, tx_c, ty_c, tz_c = invert_pose(tx, ty, tz, qx, qy, qz, qw)
            f.write(f"{idx} {qw_c:.10f} {qx_c:.10f} {qy_c:.10f} {qz_c:.10f} "
                    f"{tx_c:.10f} {ty_c:.10f} {tz_c:.10f} 1 {img_name}\n")
            f.write("\n")  # empty line for 2D points

    print(f"Wrote {images_path}")

    # Write empty points3D.txt
    points_path = os.path.join(sparse_dir, "points3D.txt")
    with open(points_path, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write("# Number of points: 0\n")

    print(f"Wrote {points_path}")

    # Create symlinks for selected images
    linked = 0
    for img_name, *_ in selected:
        src = os.path.join(args.images_dir, img_name)
        dst = os.path.join(images_out, img_name)
        if not os.path.exists(dst):
            try:
                os.symlink(src, dst)
                linked += 1
            except OSError:
                import shutil
                shutil.copy2(src, dst)
                linked += 1

    print(f"Linked/copied {linked} images to {images_out}")
    print(f"\nCOLMAP project ready at: {args.output_dir}")
    print(f"Run OpenSplat: opensplat {args.output_dir} -o output.ply")


if __name__ == "__main__":
    main()
