"""Configuration dataclasses for sam3-pcd-seg."""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class CaptureConfig:
    """Camera capture configuration."""

    # Common capture settings
    device_serial: Optional[str] = None
    rgb_width: int = 1280
    rgb_height: int = 720
    depth_width: int = 640
    depth_height: int = 576
    fps: int = 30


@dataclass
class ServerConfig:
    """Server configuration."""

    host: str = "0.0.0.0"
    port: int = 5557

    # Camera backend: "pyorbbec" (default), "ros2", or "realsense"
    camera_backend: str = "pyorbbec"
    capture: CaptureConfig = field(default_factory=CaptureConfig)

    # SAM3 model
    sam3_model_id: str = "facebook/sam3"
    device: str = "cuda"

    # Segmentation thresholds
    mask_threshold: float = 0.3
    score_threshold: float = 0.3

    # Depth range in meters
    depth_min: float = 0.1
    depth_max: float = 10.0


@dataclass
class FrameData:
    """Captured frame with intrinsics."""

    rgb: np.ndarray           # (H, W, 3) uint8, BGR
    depth: np.ndarray         # (H, W) uint16, millimeters
    color_fx: float
    color_fy: float
    color_cx: float
    color_cy: float
    depth_fx: float
    depth_fy: float
    depth_cx: float
    depth_cy: float
    width: int
    height: int


@dataclass
class SegmentationResult:
    """Result of SAM3 segmentation + 3D projection."""

    mask: np.ndarray             # (H, W) float32
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    score: float
    points: np.ndarray           # (N, 3) float32
    colors: np.ndarray           # (N, 3) float32
    num_points: int
    prompt: str
    timing_ms: float
