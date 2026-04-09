#!/usr/bin/env python3
"""Convert 3DGS PLY to compressed .splat format for web viewers.

The .splat format is a compact binary format used by web-based Gaussian Splat viewers.
Each gaussian is stored as 32 bytes:
  - position: 3x float32 (12 bytes)  
  - scale: 3x float32 encoded to uint8 via log (3 bytes) -- actually stored as rgba8
  - color: 4x uint8 RGBA (4 bytes)
  - rotation: 4x uint8 quaternion (4 bytes)

Total per splat: 32 bytes (position 12 + scale 6 packed into 3+3 + color 4 + rot 4... )

Actually the .splat format from antimatter15 is:
  position: 3x float32 = 12 bytes
  scale:    3x float32 = 12 bytes  
  color:    4x uint8   = 4 bytes (RGBA, alpha = sigmoid(opacity)*255)
  rotation: 4x uint8   = 4 bytes (quaternion normalized, mapped to 0-255)
Total: 32 bytes per gaussian
"""

import sys
import struct
import numpy as np
from plyfile import PlyData

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def main():
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    print(f"Reading {input_path}...")
    ply = PlyData.read(input_path)
    vertices = ply['vertex']
    n = len(vertices)
    print(f"  {n} gaussians")
    
    # Extract positions
    x = vertices['x'].astype(np.float32)
    y = vertices['y'].astype(np.float32)
    z = vertices['z'].astype(np.float32)
    
    # Extract scales (log space)
    sx = vertices['scale_0'].astype(np.float32)
    sy = vertices['scale_1'].astype(np.float32)
    sz = vertices['scale_2'].astype(np.float32)
    
    # Convert log scale to actual scale for .splat format
    scale_x = np.exp(sx).astype(np.float32)
    scale_y = np.exp(sy).astype(np.float32)
    scale_z = np.exp(sz).astype(np.float32)
    
    # Extract opacity and apply sigmoid
    opacity = vertices['opacity'].astype(np.float32)
    alpha = (sigmoid(opacity) * 255).clip(0, 255).astype(np.uint8)
    
    # Extract SH coefficients for color (DC component only)
    # SH DC to RGB: color = SH_C0 * sh_dc + 0.5
    SH_C0 = 0.28209479177387814
    
    # Try different naming conventions
    try:
        r = vertices['f_dc_0'].astype(np.float32)
        g = vertices['f_dc_1'].astype(np.float32) 
        b = vertices['f_dc_2'].astype(np.float32)
    except ValueError:
        r = vertices['red'].astype(np.float32) / 255.0
        g = vertices['green'].astype(np.float32) / 255.0
        b = vertices['blue'].astype(np.float32) / 255.0
        SH_C0 = 1.0  # already in color space
    
    red   = ((SH_C0 * r + 0.5) * 255).clip(0, 255).astype(np.uint8)
    green = ((SH_C0 * g + 0.5) * 255).clip(0, 255).astype(np.uint8)
    blue  = ((SH_C0 * b + 0.5) * 255).clip(0, 255).astype(np.uint8)
    
    # Extract rotation quaternion
    qw = vertices['rot_0'].astype(np.float32)
    qx = vertices['rot_1'].astype(np.float32)
    qy = vertices['rot_2'].astype(np.float32)
    qz = vertices['rot_3'].astype(np.float32)
    
    # Normalize quaternions
    norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    norm = np.maximum(norm, 1e-10)
    qw /= norm
    qx /= norm
    qy /= norm
    qz /= norm
    
    # Map quaternion from [-1,1] to [0,255]
    rot_w = ((qw * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    rot_x = ((qx * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    rot_y = ((qy * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    rot_z = ((qz * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    
    # Sort by opacity (descending) for better rendering
    order = np.argsort(-alpha)
    
    print(f"Writing {output_path}...")
    with open(output_path, 'wb') as f:
        for i in order:
            # Position: 3x float32 = 12 bytes
            f.write(struct.pack('fff', x[i], y[i], z[i]))
            # Scale: 3x float32 = 12 bytes
            f.write(struct.pack('fff', scale_x[i], scale_y[i], scale_z[i]))
            # Color: RGBA uint8 = 4 bytes
            f.write(struct.pack('BBBB', red[i], green[i], blue[i], alpha[i]))
            # Rotation: quaternion as uint8 = 4 bytes
            f.write(struct.pack('BBBB', rot_w[i], rot_x[i], rot_y[i], rot_z[i]))
    
    size_mb = n * 32 / 1024 / 1024
    print(f"Done! {n} gaussians, {size_mb:.1f} MB")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} input.ply output.splat")
        sys.exit(1)
    main()
