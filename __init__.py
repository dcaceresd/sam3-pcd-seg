"""sam3-pcd-seg: ZMQ client-server for Orbbec capture + SAM3 segmentation."""

from .config import ServerConfig, CaptureConfig, FrameData, SegmentationResult
from .client import SAM3Client

__all__ = [
    "ServerConfig",
    "CaptureConfig",
    "FrameData",
    "SegmentationResult",
    "SAM3Client",
]
