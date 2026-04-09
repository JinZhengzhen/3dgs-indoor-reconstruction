# 3D Gaussian Splatting - Indoor Scene Reconstruction

Real-time 3D reconstruction of an indoor scene using **3D Gaussian Splatting (3DGS)** with [OpenSplat](https://github.com/pierotofy/OpenSplat).

## Results

| Checkpoint | Steps | Loss | File Size |
|-----------|-------|------|-----------|
| `splat_5000.ply` | 5,000 | ~0.16 | 534 MB |
| `splat_10000.ply` | 10,000 | ~0.19 | 765 MB |
| `splat_15000.ply` | 15,000 | ~0.09 | 765 MB |
| **`splat.ply`** | **20,000** | **~0.076** | **765 MB** |

> PLY files are available in [GitHub Releases](../../releases) due to their large size.

## Pipeline

```
ROS bag → Extract images → ORB-SLAM3 trajectory (TUM) → COLMAP format → OpenSplat → 3DGS .ply
```

### Steps

1. **Image extraction**: 204 frames extracted from ROS bag at ~3 fps
2. **Camera tracking**: ORB-SLAM3 produced TUM-format trajectory
3. **Format conversion**: Custom scripts convert TUM trajectory → COLMAP text format
4. **Sparse point generation**: Synthetic 3D seed points from camera frustums (2,040 points)
5. **3DGS training**: OpenSplat with 20,000 iterations, downscale factor 2

### Training Command

```bash
opensplat \
  ./input \
  -o ./output/splat.ply \
  -n 20000 \
  -d 2 \
  --val \
  -s 5000
```

## Data

- **Camera**: PINHOLE model, 2448×2048 → downscaled to 1224×1024
- **Images**: 204 frames
- **Intrinsics**: fx=1444.43, fy=1444.34, cx=1179.5, cy=1044.9
- **Gaussians**: ~3.2M (peak) → optimized in final model

## Directory Structure

```
├── scripts/
│   ├── tum_to_colmap.py          # TUM trajectory → COLMAP text format
│   ├── generate_sparse_points.py  # Generate seed 3D points from cameras
│   ├── prepare_opensplat_input.py # Subsample images & prepare workspace
│   └── ply_to_splat.py           # Convert PLY → .splat for web viewers
├── colmap_input/
│   └── sparse/0/
│       ├── cameras.txt            # Camera intrinsics (PINHOLE)
│       ├── images.txt             # Camera poses (204 frames)
│       └── points3D.txt           # Seed point cloud (2,040 points)
├── output/
│   └── cameras.json               # Output camera parameters
├── .gitignore
└── README.md
```

## Viewing the Results

### Quick Start (Web)

1. Download `splat.ply` or `splat.splat` from [Releases](../../releases/tag/v1.0)
2. Open [PlayCanvas Viewer](https://playcanvas.com/viewer) or [SuperSplat Editor](https://playcanvas.com/supersplat/editor)
3. Drag & drop the file into the viewer

Or paste this URL directly in the PlayCanvas Viewer's "Load from URL" field:
```
https://github.com/JinZhengzhen/3dgs-indoor-reconstruction/releases/download/v1.0/splat.ply
```

### Available Formats

| File | Size | Format |
|------|------|--------|
| `splat.ply` | 765 MB | Standard 3DGS PLY (full precision) |
| `splat.splat` | 99 MB | Compact binary format (faster loading) |

### Compatible Viewers

- [PlayCanvas Viewer](https://playcanvas.com/viewer) — supports `.ply` URL loading
- [SuperSplat Editor](https://playcanvas.com/supersplat/editor) — web-based, drag & drop
- [gsplat.js Viewer](https://github.com/nicovanbentum/GaussianSplatViewer)
- [Luma AI](https://lumalabs.ai/interactive-scenes)

## Dependencies

- [OpenSplat](https://github.com/pierotofy/OpenSplat) (built with CUDA + PyTorch)
- Python 3.10+ with numpy, scipy, transforms3d
- ORB-SLAM3 (for camera tracking)

## License

MIT
