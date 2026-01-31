"""
CS3630 Lab 1

You will implement an **instance segmentation** method in `solve()`.

Goal
- Given an RGB image + depth, output an **instance mask**:
  - 0 = background
  - 1..N = object instance IDs (contiguous integers)

Function signature (do not change):
    solve(rgb, depth_m, K, params=None) -> SegmentationResult

Inputs:
- rgb:     (H, W, 3) uint8   RGB image in **RGB** channel order
- depth_m: (H, W)    float32 depth in **meters**
- K:       Intrinsics object with fields (fx, fy, cx, cy)

Output:
- SegmentationResult with fields:
  - labels:      (H, W) int32, 0=background, 1..N=instances
  - num_objects: int, number of instances N
"""

from __future__ import annotations
from typing import Dict, Any, Optional
import numpy as np

from utils.segmentation_types import SegmentationResult
from utils.ocid_io import Intrinsics
from baseline import baseline_solve


DEFAULT_PARAMS = {
    'max_range_m': 2.0,
    'min_object_size': 800,
    'ransac': {
        'iters': 2000,
        'inlier_thresh_m': 0.008,
        'min_inliers': 5000,
        'seed': 0
    }
}


def solve(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    K: Intrinsics,
    params: Optional[Dict[str, Any]] = None,
) -> SegmentationResult:
    """
    Implement your instance segmentation method here.

    Args:
        rgb: (H, W, 3) uint8 RGB image (RGB order)
        depth_m: (H, W) float32 depth in meters
        K: camera intrinsics (fx, fy, cx, cy)
        params: optional config dict (you can define your own keys)

    Returns:
        SegmentationResult:
            labels: (H, W) int32, 0=background, 1..N=instances
            num_objects: int, number of instances
    """
    # ====================================================================
    # TODO: Replace baseline_solve with your own method
    # ====================================================================

    # You may still call baseline_solve() to get a foreground/table mask. 
    # But please change it to your own method before submission
    
    if params is None:
        params = DEFAULT_PARAMS

    
    np.random.seed(42)
    H, W = depth_m.shape
    max_range = float(params.get('max_range_m', 2.0))
    ransac_cfg = params.get('ransac', {})
    min_area = int(params.get('min_object_size', 800))
    return baseline_solve(
        rgb,
        depth_m,
        K,
        params={
            'max_range_m': max_range,
            'min_object_size': min_area,
            'ransac': ransac_cfg
        },
        seed=42
    )


    # ====================================================================
