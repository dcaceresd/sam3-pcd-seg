"""ZMQ server: captures frames from Orbbec camera and runs SAM3 segmentation.

Usage:
    # With ROS2 camera backend (default):
    python server.py

    # With RealSense direct capture:
    python server.py --camera_backend realsense

    # Custom host/port:
    python server.py --host 127.0.0.1 --port 5558
"""

import argparse
import logging
import time

import numpy as np
import zmq
import msgpack
import msgpack_numpy

msgpack_numpy.patch()

from .config import ServerConfig, CaptureConfig
from .capture import create_capture
from .segmenter import SAM3Segmenter

logger = logging.getLogger(__name__)


class SAM3Server:
    """ZMQ REP server that captures + segments on each request.

    Protocol (msgpack over ZMQ REP socket):
        Request:  {"action": "capture_segment", "prompt": "box", ...}
                  {"action": "health"}
                  {"action": "metadata"}
        Response: msgpack-encoded dict with results or error.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self._capture = create_capture(config.capture, config.camera_backend)
        self._segmenter = SAM3Segmenter(config)

    def serve_forever(self):
        """Load model, then loop handling requests."""
        self._segmenter.load_model()

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        bind_addr = f"tcp://{self.config.host}:{self.config.port}"
        socket.bind(bind_addr)
        logger.info("SAM3 server listening on %s", bind_addr)

        try:
            while True:
                raw = socket.recv()
                try:
                    request = msgpack.unpackb(raw, raw=False)
                    response = self._handle(request)
                except Exception as exc:
                    logger.exception("Error handling request")
                    response = {"error": str(exc)}
                socket.send(msgpack.packb(response, use_bin_type=True))
        except KeyboardInterrupt:
            logger.info("Shutting down")
        finally:
            socket.close()
            ctx.term()

    def _handle(self, request: dict) -> dict:
        action = request.get("action")
        if action == "health":
            return {"status": "ok"}
        if action == "metadata":
            return {
                "camera_backend": self.config.camera_backend,
                "sam3_model": self.config.sam3_model_id,
                "device": self._segmenter.device,
                "mask_threshold": self.config.mask_threshold,
            }
        if action == "capture_segment":
            return self._handle_capture_segment(request)
        if action == "segment_image":
            return self._handle_segment_image(request)
        return {"error": f"Unknown action: {action}"}

    def _handle_capture_segment(self, request: dict) -> dict:
        prompt = request.get("prompt", "")
        if not prompt:
            return {"error": "Missing required field 'prompt'"}

        point_prompts = request.get("point_prompts")
        box_prompt = request.get("box_prompt")
        timeout_s = float(request.get("timeout_s", 10.0))

        # Capture frame
        t0 = time.monotonic()
        frame = self._capture.capture(timeout_s=timeout_s)
        capture_ms = (time.monotonic() - t0) * 1000

        # Segment
        result = self._segmenter.segment(
            frame=frame,
            prompt=prompt,
            point_prompts=point_prompts,
            box_prompt=tuple(box_prompt) if box_prompt else None,
        )

        return {
            "mask": result.mask,
            "bbox": list(result.bbox),
            "score": result.score,
            "points": result.points,
            "colors": result.colors,
            "num_points": result.num_points,
            "prompt": result.prompt,
            "rgb": frame.rgb,
            "timing": {
                "capture_ms": capture_ms,
                "segment_ms": result.timing_ms,
                "total_ms": capture_ms + result.timing_ms,
            },
        }

    def _handle_segment_image(self, request: dict) -> dict:
        """Segment an image sent by the client (no camera capture)."""
        prompt = request.get("prompt", "")
        if not prompt:
            return {"error": "Missing required field 'prompt'"}

        rgb = request.get("rgb")
        depth = request.get("depth")
        intrinsics = request.get("intrinsics")

        if rgb is None or depth is None or intrinsics is None:
            return {"error": "Missing required fields: rgb, depth, intrinsics"}

        from .config import FrameData

        rgb = np.asarray(rgb, dtype=np.uint8)
        depth = np.asarray(depth, dtype=np.uint16)

        frame = FrameData(
            rgb=rgb,
            depth=depth,
            color_fx=float(intrinsics["color_fx"]),
            color_fy=float(intrinsics["color_fy"]),
            color_cx=float(intrinsics["color_cx"]),
            color_cy=float(intrinsics["color_cy"]),
            depth_fx=float(intrinsics["depth_fx"]),
            depth_fy=float(intrinsics["depth_fy"]),
            depth_cx=float(intrinsics["depth_cx"]),
            depth_cy=float(intrinsics["depth_cy"]),
            width=rgb.shape[1],
            height=rgb.shape[0],
        )

        point_prompts = request.get("point_prompts")
        box_prompt = request.get("box_prompt")

        result = self._segmenter.segment(
            frame=frame,
            prompt=prompt,
            point_prompts=point_prompts,
            box_prompt=tuple(box_prompt) if box_prompt else None,
        )

        return {
            "mask": result.mask,
            "bbox": list(result.bbox),
            "score": result.score,
            "points": result.points,
            "colors": result.colors,
            "num_points": result.num_points,
            "prompt": result.prompt,
            "timing": {"segment_ms": result.timing_ms},
        }


def parse_args():
    parser = argparse.ArgumentParser(description="SAM3 capture + segmentation ZMQ server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=5557, help="Bind port")
    parser.add_argument(
        "--camera_backend",
        type=str,
        default="pyorbbec",
        choices=["pyorbbec", "ros2", "realsense"],
        help="Camera backend",
    )
    parser.add_argument("--model", type=str, default="facebook/sam3", help="SAM3 model ID")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device")
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    config = ServerConfig(
        host=args.host,
        port=args.port,
        camera_backend=args.camera_backend,
        sam3_model_id=args.model,
        device=args.device,
    )

    server = SAM3Server(config)
    server.serve_forever()


if __name__ == "__main__":
    main()
