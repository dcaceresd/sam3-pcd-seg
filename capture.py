"""Camera capture backends: Orbbec SDK (direct), ROS2 topics, and RealSense.

Default backend is pyorbbec — no ROS2 required.
"""

import logging
import time
from typing import Optional

import cv2
import numpy as np

from .config import CaptureConfig, FrameData

logger = logging.getLogger(__name__)


class OrbbecSDKCapture:
    """Capture frames directly from Orbbec camera via pyorbbecsdk (no ROS2)."""

    def __init__(self, config: CaptureConfig):
        self.config = config
        self._pipeline = None
        self._started = False

    def _find_profile(self, sensor, width, height, fmt, fps):
        """Find a matching video stream profile, or return closest/default."""
        import pyorbbecsdk as obsdk

        profiles = sensor.get_stream_profile_list()

        # Try exact match
        for i in range(profiles.get_count()):
            p = profiles.get_stream_profile_by_index(i)
            vp = p.as_video_stream_profile()
            if (vp.get_width() == width and vp.get_height() == height
                    and vp.get_format() == fmt and vp.get_fps() == fps):
                return p

        # Closest resolution with matching format and fps
        best = None
        best_diff = float("inf")
        for i in range(profiles.get_count()):
            p = profiles.get_stream_profile_by_index(i)
            vp = p.as_video_stream_profile()
            if vp.get_format() == fmt and vp.get_fps() == fps:
                diff = abs(vp.get_width() - width) + abs(vp.get_height() - height)
                if diff < best_diff:
                    best_diff = diff
                    best = p

        return best if best is not None else profiles.get_default_video_stream_profile()

    def start(self):
        """Start the Orbbec pipeline."""
        import pyorbbecsdk as obsdk

        ctx = obsdk.Context()
        devices = ctx.query_devices()
        if devices.get_count() == 0:
            raise RuntimeError("No Orbbec device found")

        dev = devices.get_device_by_index(0)
        logger.info("Orbbec device: %s", dev.get_device_info().get_name())

        sensors = dev.get_sensor_list()
        color_sensor = sensors.get_sensor_by_type(obsdk.OBSensorType.COLOR_SENSOR)
        depth_sensor = sensors.get_sensor_by_type(obsdk.OBSensorType.DEPTH_SENSOR)

        if color_sensor is None or depth_sensor is None:
            raise RuntimeError("Color or depth sensor not found")

        color_profile = self._find_profile(
            color_sensor, self.config.rgb_width, self.config.rgb_height,
            obsdk.OBFormat.BGR, self.config.fps,
        )
        depth_profile = self._find_profile(
            depth_sensor, self.config.depth_width, self.config.depth_height,
            obsdk.OBFormat.Y16, self.config.fps,
        )

        cvp = color_profile.as_video_stream_profile()
        dvp = depth_profile.as_video_stream_profile()
        logger.info(
            "Color: %dx%d@%d fmt=%d, Depth: %dx%d@%d fmt=%d",
            cvp.get_width(), cvp.get_height(), cvp.get_fps(), cvp.get_format(),
            dvp.get_width(), dvp.get_height(), dvp.get_fps(), dvp.get_format(),
        )

        self._pipeline = obsdk.Pipeline()
        cfg = obsdk.Config()
        cfg.enable_stream(color_profile)
        cfg.enable_stream(depth_profile)
        cfg.set_depth_scale_require(False)

        self._pipeline.start(cfg)
        self._started = True

        # Warmup — need frames for depth engine to initialize
        for _ in range(15):
            try:
                fs = self._pipeline.wait_for_frames(200)
                if fs.get_depth_frame() is not None and fs.get_color_frame() is not None:
                    break
            except Exception:
                pass
        time.sleep(0.5)

        logger.info("Orbbec pipeline started")

    def capture(self, timeout_s: float = 5.0) -> FrameData:
        """Capture one synchronized RGB+depth frame."""
        if not self._started:
            self.start()

        timeout_ms = int(timeout_s * 1000)
        frameset = self._pipeline.wait_for_frames(timeout_ms)

        color_frame = frameset.get_color_frame()
        depth_frame = frameset.get_depth_frame()

        if color_frame is None:
            raise RuntimeError("No color frame from Orbbec camera")
        if depth_frame is None:
            raise RuntimeError("No depth frame from Orbbec camera")

        cvf = color_frame.as_video_frame()
        dvf = depth_frame.as_depth_frame()

        # get_data() returns flat array — reshape to (H, W, C) and (H, W)
        rgb = cvf.get_data().reshape(cvf.get_height(), cvf.get_width(), 3)
        depth = dvf.get_data().view(np.uint16).reshape(dvf.get_height(), dvf.get_width())

        cam_param = self._pipeline.get_camera_param()
        color_intr = cam_param.rgb_intrinsic
        depth_intr = cam_param.depth_intrinsic

        frame = FrameData(
            rgb=rgb,
            depth=depth,
            color_fx=float(color_intr.fx),
            color_fy=float(color_intr.fy),
            color_cx=float(color_intr.cx),
            color_cy=float(color_intr.cy),
            depth_fx=float(depth_intr.fx),
            depth_fy=float(depth_intr.fy),
            depth_cx=float(depth_intr.cx),
            depth_cy=float(depth_intr.cy),
            width=int(color_intr.width),
            height=int(color_intr.height),
        )
        logger.info("Captured frame: %dx%d", frame.width, frame.height)
        return frame

    def stop(self):
        if self._pipeline is not None and self._started:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._started = False

    def __del__(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()


class OrbbecROS2Capture:
    """Capture frames by subscribing to Orbbec ROS2 topics.

    Only used when backend='ros2' is explicitly set.
    """

    def __init__(self, config: CaptureConfig):
        self.config = config
        self._rgb: Optional[np.ndarray] = None
        self._depth: Optional[np.ndarray] = None
        self._color_k: Optional[list] = None
        self._depth_k: Optional[list] = None
        self._color_w: Optional[int] = None
        self._color_h: Optional[int] = None
        self._got = {"rgb": False, "depth": False, "color_info": False, "depth_info": False}

    def capture(self, timeout_s: float = 10.0) -> FrameData:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image, CameraInfo
        from cv_bridge import CvBridge

        bridge = CvBridge()

        if not rclpy.ok():
            rclpy.init()

        node = Node("sam3_capture_once")

        node.create_subscription(
            Image, "/camera/color/image_raw",
            lambda msg: self._on_rgb(msg, bridge), 10
        )
        node.create_subscription(
            Image, "/camera/depth/image_raw",
            lambda msg: self._on_depth(msg, bridge), 10
        )
        node.create_subscription(
            CameraInfo, "/camera/color/camera_info", self._on_color_info, 10
        )
        node.create_subscription(
            CameraInfo, "/camera/depth/camera_info", self._on_depth_info, 10
        )

        logger.info("Waiting for camera data (timeout %.1fs)...", timeout_s)
        deadline = time.monotonic() + timeout_s

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if all(self._got.values()):
                break

        node.destroy_node()

        if not all(self._got.values()):
            missing = [k for k, v in self._got.items() if not v]
            raise TimeoutError(f"Did not receive: {missing} within {timeout_s}s")

        frame = FrameData(
            rgb=self._rgb,
            depth=self._depth,
            color_fx=float(self._color_k[0]),
            color_fy=float(self._color_k[4]),
            color_cx=float(self._color_k[2]),
            color_cy=float(self._color_k[5]),
            depth_fx=float(self._depth_k[0]),
            depth_fy=float(self._depth_k[4]),
            depth_cx=float(self._depth_k[2]),
            depth_cy=float(self._depth_k[5]),
            width=self._color_w,
            height=self._color_h,
        )
        logger.info("Captured frame: %dx%d", frame.width, frame.height)
        return frame

    def _on_rgb(self, msg, bridge):
        if not self._got["rgb"]:
            self._rgb = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self._got["rgb"] = True

    def _on_depth(self, msg, bridge):
        if not self._got["depth"]:
            self._depth = bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
            self._got["depth"] = True

    def _on_color_info(self, msg):
        if not self._got["color_info"]:
            self._color_k = list(msg.k)
            self._color_w = msg.width
            self._color_h = msg.height
            self._got["color_info"] = True

    def _on_depth_info(self, msg):
        if not self._got["depth_info"]:
            self._depth_k = list(msg.k)
            self._got["depth_info"] = True


class RealSenseCapture:
    """Capture frames directly from RealSense via pyrealsense2."""

    def __init__(self, config: CaptureConfig):
        self.config = config
        self._pipeline = None
        self._align = None

    def start(self):
        import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        rs_config = rs.config()

        if self.config.device_serial:
            rs_config.enable_device(self.config.device_serial)

        rs_config.enable_stream(
            rs.stream.color,
            self.config.rgb_width,
            self.config.rgb_height,
            rs.format.bgr8,
            self.config.fps,
        )
        rs_config.enable_stream(
            rs.stream.depth,
            self.config.depth_width,
            self.config.depth_height,
            rs.format.z16,
            self.config.fps,
        )

        self._pipeline.start(rs_config)
        self._align = rs.align(rs.stream.color)

        for _ in range(30):
            self._pipeline.wait_for_frames()

        logger.info("RealSense pipeline started")

    def capture(self, timeout_s: float = 5.0) -> FrameData:
        import pyrealsense2 as rs

        if self._pipeline is None:
            self.start()

        frames = self._pipeline.wait_for_frames(timeout_ms=int(timeout_s * 1000))
        aligned = self._align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to get frames from RealSense")

        rgb = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())

        color_intr = color_frame.profile.as_video_stream_profile().intrinsics
        depth_intr = depth_frame.profile.as_video_stream_profile().intrinsics

        frame = FrameData(
            rgb=rgb,
            depth=depth,
            color_fx=color_intr.fx,
            color_fy=color_intr.fy,
            color_cx=color_intr.ppx,
            color_cy=color_intr.ppy,
            depth_fx=depth_intr.fx,
            depth_fy=depth_intr.fy,
            depth_cx=depth_intr.ppx,
            depth_cy=depth_intr.ppy,
            width=color_intr.width,
            height=color_intr.height,
        )
        logger.info("Captured frame: %dx%d", frame.width, frame.height)
        return frame

    def stop(self):
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def __del__(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()


def create_capture(config: CaptureConfig, backend: str = "pyorbbec"):
    """Factory: return the appropriate capture backend.

    Backends:
        pyorbbec  — direct Orbbec SDK (default, no ROS2)
        ros2      — ROS2 topics (requires rclpy, cv_bridge)
        realsense — pyrealsense2
    """
    if backend == "pyorbbec":
        return OrbbecSDKCapture(config)
    elif backend == "ros2":
        return OrbbecROS2Capture(config)
    elif backend == "realsense":
        return RealSenseCapture(config)
    else:
        raise ValueError(
            f"Unknown backend: {backend!r}. Use 'pyorbbec', 'ros2', or 'realsense'."
        )
