"""SAM3 segmentation + 3D point cloud projection.

Combines logic from sam3_orbbec_process.py (SAM3 inference) and
orbbec_capture.py (depth-to-3D projection with intrinsics).
"""

import logging
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .config import FrameData, SegmentationResult, ServerConfig

logger = logging.getLogger(__name__)


class SAM3Segmenter:
    """Load SAM3 once, segment on demand, project masks to 3D."""

    def __init__(self, config: ServerConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() and config.device == "cuda" else "cpu"
        self._processor = None
        self._model = None

    def load_model(self):
        """Load SAM3 processor and model from HuggingFace."""
        from transformers import Sam3Processor, Sam3Model

        logger.info("Loading SAM3 model: %s on %s", self.config.sam3_model_id, self.device)
        t0 = time.monotonic()

        self._processor = Sam3Processor.from_pretrained(self.config.sam3_model_id)
        self._model = Sam3Model.from_pretrained(self.config.sam3_model_id).to(self.device)

        elapsed = time.monotonic() - t0
        logger.info("SAM3 model loaded in %.1fs", elapsed)

    def segment(
        self,
        frame: FrameData,
        prompt: str,
        point_prompts: Optional[List[Tuple[float, float]]] = None,
        box_prompt: Optional[Tuple[int, int, int, int]] = None,
    ) -> SegmentationResult:
        """Run SAM3 segmentation on a captured frame and project to 3D.

        Args:
            frame: Captured FrameData with RGB, depth, intrinsics.
            prompt: Text prompt for SAM3 (e.g. "box", "cup").
            point_prompts: Optional list of (x, y) pixel coordinates.
            box_prompt: Optional (x1, y1, x2, y2) bounding box.

        Returns:
            SegmentationResult with mask, bbox, score, 3D points, colors.
        """
        if self._model is None:
            self.load_model()

        t0 = time.monotonic()

        rgb = cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2RGB)
        rgb_pil = Image.fromarray(rgb)
        h, w = rgb.shape[:2]

        # Build SAM3 inputs
        inputs = self._processor(
            images=rgb_pil,
            text=prompt,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_instance_segmentation(
            outputs,
            threshold=self.config.score_threshold,
            mask_threshold=self.config.mask_threshold,
            target_sizes=[[h, w]],
        )[0]

        if len(results.get("masks", [])) == 0:
            logger.info("No detections for prompt '%s'", prompt)
            return SegmentationResult(
                mask=np.zeros((h, w), dtype=np.float32),
                bbox=(0, 0, 0, 0),
                score=0.0,
                points=np.empty((0, 3), dtype=np.float32),
                colors=np.empty((0, 3), dtype=np.float32),
                num_points=0,
                prompt=prompt,
                timing_ms=(time.monotonic() - t0) * 1000,
            )

        scores = results["scores"]
        best_idx = scores.argmax().item()
        mask = results["masks"][best_idx].detach().cpu().numpy().squeeze()
        bbox = results["boxes"][best_idx].detach().cpu().numpy()
        score = float(scores[best_idx])

        x1, y1, x2, y2 = bbox.astype(int)
        logger.info("'%s' score=%.3f bbox=(%d,%d,%d,%d)", prompt, score, x1, y1, x2, y2)

        # Project mask to 3D
        points, colors = self._project_to_3d(mask, frame)

        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info("Segmented %d points in %.1fms", len(points), elapsed_ms)

        return SegmentationResult(
            mask=mask,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            score=score,
            points=points,
            colors=colors,
            num_points=len(points),
            prompt=prompt,
            timing_ms=elapsed_ms,
        )

    def _project_to_3d(
        self, mask: np.ndarray, frame: FrameData
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project masked depth pixels to 3D using camera intrinsics.

        Logic from orbbec_capture.py:77-106 and sam3_orbbec_process.py:66-83.
        """
        h, w = frame.depth.shape
        u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))
        z = frame.depth.astype(np.float32) / 1000.0  # mm -> meters

        valid_depth = (z > self.config.depth_min) & (z < self.config.depth_max)

        # 3D points in depth camera frame
        x_3d = ((u_coords - frame.depth_cx) * z / frame.depth_fx).astype(np.float32)
        y_3d = ((v_coords - frame.depth_cy) * z / frame.depth_fy).astype(np.float32)

        # Flatten valid depth points
        valid_x = x_3d[valid_depth]
        valid_y = y_3d[valid_depth]
        valid_z = z[valid_depth]

        # Project to color camera pixel coordinates
        pix_x = ((valid_x / valid_z) * frame.color_fx + frame.color_cx).astype(int)
        pix_y = ((valid_y / valid_z) * frame.color_fy + frame.color_cy).astype(int)

        # Filter to color image bounds
        in_bounds = (pix_x >= 0) & (pix_x < frame.width) & (pix_y >= 0) & (pix_y < frame.height)

        final_x = valid_x[in_bounds]
        final_y = valid_y[in_bounds]
        final_z = valid_z[in_bounds]
        pix_x_in = pix_x[in_bounds]
        pix_y_in = pix_y[in_bounds]

        # Apply SAM3 mask
        mask_binary = mask > self.config.mask_threshold
        mask_hits = mask_binary[pix_y_in, pix_x_in]

        segmented_pts = np.stack([final_x[mask_hits], final_y[mask_hits], final_z[mask_hits]], axis=1)

        # Get colors from RGB image
        rgb_float = cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        segmented_colors = rgb_float[pix_y_in[mask_hits], pix_x_in[mask_hits]]

        return segmented_pts.astype(np.float32), segmented_colors.astype(np.float32)
