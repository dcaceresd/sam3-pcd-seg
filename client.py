"""Lightweight ZMQ client for SAM3 capture + segmentation server.

Only depends on pyzmq, msgpack, msgpack-numpy, and numpy.
No torch or CUDA needed on the client side.

Usage:
    from sam3_pcd_seg.client import SAM3Client

    client = SAM3Client("localhost", 5557)
    result = client.capture_and_segment("box")
    print(result["num_points"], "points segmented")

    # With spatial prompts:
    result = client.capture_and_segment("cup", point_prompts=[[320, 240]])
    result = client.capture_and_segment("box", box_prompt=[100, 100, 400, 400])
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import zmq
import msgpack
import msgpack_numpy

msgpack_numpy.patch()

logger = logging.getLogger(__name__)


class SAM3Client:
    """Client that connects to a SAM3 ZMQ server for remote segmentation."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5557,
        timeout_ms: int = 60_000,
        wait_for_server: bool = True,
        retry_interval_s: float = 2.0,
    ):
        self._addr = f"tcp://{host}:{port}"
        self._timeout_ms = timeout_ms
        self._ctx = zmq.Context()
        self._socket: Optional[zmq.Socket] = None
        self._server_metadata: Optional[dict] = None

        if wait_for_server:
            self._wait_for_server(retry_interval_s)

    def _create_socket(self) -> zmq.Socket:
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self._addr)
        return sock

    def _wait_for_server(self, retry_interval_s: float) -> None:
        logger.info("Waiting for SAM3 server at %s ...", self._addr)
        while True:
            try:
                self._socket = self._create_socket()
                self._server_metadata = self._request({"action": "metadata"})
                logger.info("Connected: %s", self._server_metadata)
                return
            except (zmq.error.Again, zmq.error.ZMQError):
                logger.info("Server not ready, retrying in %.1fs ...", retry_interval_s)
                if self._socket is not None:
                    self._socket.close()
                    self._socket = None
                time.sleep(retry_interval_s)

    def _ensure_connected(self) -> None:
        if self._socket is None:
            self._socket = self._create_socket()

    def _request(self, payload: dict) -> dict:
        self._ensure_connected()
        self._socket.send(msgpack.packb(payload, use_bin_type=True))
        raw = self._socket.recv()
        response = msgpack.unpackb(raw, raw=False)
        if "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    @property
    def server_metadata(self) -> Optional[dict]:
        return self._server_metadata

    def health_check(self) -> bool:
        try:
            resp = self._request({"action": "health"})
            return resp.get("status") == "ok"
        except Exception:
            return False

    def get_metadata(self) -> dict:
        return self._request({"action": "metadata"})

    def capture_and_segment(
        self,
        prompt: str,
        point_prompts: Optional[List[Tuple[float, float]]] = None,
        box_prompt: Optional[Tuple[int, int, int, int]] = None,
        timeout_s: float = 10.0,
    ) -> Dict:
        """Capture a frame from the server's camera and run SAM3 segmentation.

        Args:
            prompt: Text prompt (e.g. "box", "cup").
            point_prompts: Optional [(x, y), ...] pixel coordinates.
            box_prompt: Optional (x1, y1, x2, y2) bounding box.
            timeout_s: Camera capture timeout.

        Returns:
            Dict with keys: mask, bbox, score, points, colors, num_points, timing.
        """
        payload = {
            "action": "capture_segment",
            "prompt": prompt,
            "timeout_s": timeout_s,
        }
        if point_prompts is not None:
            payload["point_prompts"] = [list(p) for p in point_prompts]
        if box_prompt is not None:
            payload["box_prompt"] = list(box_prompt)

        response = self._request(payload)
        response["points"] = np.asarray(response["points"], dtype=np.float32)
        response["colors"] = np.asarray(response["colors"], dtype=np.float32)
        response["mask"] = np.asarray(response["mask"], dtype=np.float32)
        if "rgb" in response:
            response["rgb"] = np.asarray(response["rgb"], dtype=np.uint8)
        return response

    def segment_image(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: Dict[str, float],
        prompt: str,
        point_prompts: Optional[List[Tuple[float, float]]] = None,
        box_prompt: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict:
        """Send an already-captured image to the server for segmentation.

        Args:
            rgb: (H, W, 3) uint8 BGR image.
            depth: (H, W) uint16 depth in millimeters.
            intrinsics: Dict with color_fx, color_fy, color_cx, color_cy,
                        depth_fx, depth_fy, depth_cx, depth_cy.
            prompt: Text prompt.
            point_prompts: Optional point prompts.
            box_prompt: Optional box prompt.

        Returns:
            Dict with keys: mask, bbox, score, points, colors, num_points, timing.
        """
        payload = {
            "action": "segment_image",
            "prompt": prompt,
            "rgb": rgb,
            "depth": depth,
            "intrinsics": intrinsics,
        }
        if point_prompts is not None:
            payload["point_prompts"] = [list(p) for p in point_prompts]
        if box_prompt is not None:
            payload["box_prompt"] = list(box_prompt)

        response = self._request(payload)
        response["points"] = np.asarray(response["points"], dtype=np.float32)
        response["colors"] = np.asarray(response["colors"], dtype=np.float32)
        response["mask"] = np.asarray(response["mask"], dtype=np.float32)
        return response

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        self._ctx.term()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
