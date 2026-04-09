#!/usr/bin/env python3
"""
Generate synthetic sparse 3D points from camera trajectory for OpenSplat.
Creates points by projecting random depth samples from each camera viewpoint.
"""

import os
import struct
import argparse
import numpy as np


def quat_to_rotmat(qx, qy, qz, qw):
    """Convert quaternion to 3x3 rotation matrix."""
    return np.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)]
    ])


def read_tum_trajectory(path):
    poses = []
    with open(path, 'r') as f:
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
    return poses


def generate_points_from_cameras(poses, fx, fy, cx, cy, width, height,
                                  num_points_per_cam=5, min_depth=2.0, max_depth=50.0):
    """Generate 3D points by back-projecting random pixels at random depths."""
    np.random.seed(42)
    all_points = []

    for ts, tx, ty, tz, qx, qy, qz, qw in poses:
        # Camera-to-world transform
        R = quat_to_rotmat(qx, qy, qz, qw)
        t = np.array([tx, ty, tz])

        for _ in range(num_points_per_cam):
            # Random pixel
            u = np.random.uniform(width * 0.1, width * 0.9)
            v = np.random.uniform(height * 0.1, height * 0.9)
            # Random depth
            depth = np.random.uniform(min_depth, max_depth)

            # Unproject to camera coordinates
            x_cam = (u - cx) / fx * depth
            y_cam = (v - cy) / fy * depth
            z_cam = depth

            # Transform to world coordinates
            p_world = R @ np.array([x_cam, y_cam, z_cam]) + t
            # Random color (gray-ish)
            r, g, b = np.random.randint(80, 200, size=3)
            all_points.append((*p_world, r, g, b))

    return all_points


def write_points3d_text(path, points):
    """Write COLMAP text format points3D.txt"""
    with open(path, 'w') as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(points)}\n")
        for i, (x, y, z, r, g, b) in enumerate(points, 1):
            # error=1.0, empty track
            f.write(f"{i} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 1.0\n")


def write_points3d_binary(path, points):
    """Write COLMAP binary format points3D.bin"""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(points)))  # num_points
        for i, (x, y, z, r, g, b) in enumerate(points, 1):
            f.write(struct.pack('<Q', i))       # point3D_id
            f.write(struct.pack('<ddd', x, y, z))  # xyz
            f.write(struct.pack('<BBB', int(r), int(g), int(b)))  # rgb
            f.write(struct.pack('<d', 1.0))     # error
            f.write(struct.pack('<Q', 0))       # track_length = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", required=True, help="TUM trajectory file")
    parser.add_argument("--output-dir", required=True, help="COLMAP sparse/0 dir")
    parser.add_argument("--step", type=int, default=10, help="Sample every Nth pose")
    parser.add_argument("--points-per-cam", type=int, default=8)
    parser.add_argument("--min-depth", type=float, default=3.0)
    parser.add_argument("--max-depth", type=float, default=40.0)
    parser.add_argument("--fx", type=float, default=1444.43)
    parser.add_argument("--fy", type=float, default=1444.34)
    parser.add_argument("--cx", type=float, default=1179.50)
    parser.add_argument("--cy", type=float, default=1044.90)
    parser.add_argument("--width", type=int, default=2448)
    parser.add_argument("--height", type=int, default=2048)
    args = parser.parse_args()

    poses = read_tum_trajectory(args.traj)
    sampled_poses = poses[::args.step]
    print(f"Total poses: {len(poses)}, sampled: {len(sampled_poses)}")

    points = generate_points_from_cameras(
        sampled_poses,
        args.fx, args.fy, args.cx, args.cy, args.width, args.height,
        num_points_per_cam=args.points_per_cam,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )
    print(f"Generated {len(points)} 3D points")

    txt_path = os.path.join(args.output_dir, "points3D.txt")
    bin_path = os.path.join(args.output_dir, "points3D.bin")

    write_points3d_text(txt_path, points)
    write_points3d_binary(bin_path, points)
    print(f"Wrote {txt_path} and {bin_path}")


if __name__ == "__main__":
    main()
