"""Capture, segment, and save results to a folder.

Usage:
    python -m sam3_pcd_seg.save_results "box"
    python -m sam3_pcd_seg.save_results "cup" --output-dir ./results
    python -m sam3_pcd_seg.save_results "box" --point-prompts 320,240
    python -m sam3_pcd_seg.save_results "box" --box-prompt 100,100,400,400
"""

import argparse
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .client import SAM3Client

logger = logging.getLogger(__name__)


def save_results(result: dict, output_dir: str, prompt: str):
    """Save segmentation results to a folder."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    folder = Path(output_dir) / f"{prompt}_{ts}"
    folder.mkdir(parents=True, exist_ok=True)

    # Save mask as PNG (scale float [0,1] to uint8 [0,255])
    mask = np.asarray(result["mask"], dtype=np.float32)
    mask_u8 = (mask * 255).astype(np.uint8)

    # Save raw mask
    cv2.imwrite(str(folder / "mask.png"), mask_u8)

    # Save RGB image with mask overlay
    if "rgb" in result:
        rgb = np.asarray(result["rgb"], dtype=np.uint8)
        colored_mask = np.zeros_like(rgb)
        colored_mask[mask > 0.5] = [0, 255, 0]
        overlay = cv2.addWeighted(rgb, 1.0, colored_mask, 0.4, 0)
        cv2.imwrite(str(folder / "segmentation.png"), overlay)

    # Save point cloud as PLY
    points = np.asarray(result["points"], dtype=np.float32)
    colors = np.asarray(result["colors"], dtype=np.float32)
    _write_ply(folder / "points.ply", points, colors)

    # Save metadata as JSON
    import json

    metadata = {
        "prompt": result["prompt"],
        "bbox": [int(x) for x in result["bbox"]],
        "score": float(result["score"]),
        "num_points": int(result["num_points"]),
        "timing": {k: float(v) for k, v in result["timing"].items()},
    }
    with open(folder / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Save points and colors as separate numpy files
    np.save(folder / "points.npy", points)
    np.save(folder / "colors.npy", colors)

    logger.info("Results saved to %s", folder)
    return folder


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray):
    """Write a PLY file with vertex positions and RGB colors."""
    n = len(points)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    colors_u8 = (colors * 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write(header)
        for i in range(n):
            f.write(
                f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f} "
                f"{colors_u8[i,0]} {colors_u8[i,1]} {colors_u8[i,2]}\n"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Capture, segment, and save results")
    parser.add_argument("prompt", type=str, help="Text prompt for SAM3")
    parser.add_argument("--output-dir", type=str, default="./results", help="Output folder")
    parser.add_argument("--host", type=str, default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=5557, help="Server port")
    parser.add_argument("--point-prompts", type=str, default=None, help="x,y pairs separated by semicolons, e.g. '320,240;100,100'")
    parser.add_argument("--box-prompt", type=str, default=None, help="x1,y1,x2,y2")
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    client = SAM3Client(args.host, args.port)

    point_prompts = None
    if args.point_prompts:
        point_prompts = [
            tuple(float(v) for v in pair.split(","))
            for pair in args.point_prompts.split(";")
        ]

    box_prompt = None
    if args.box_prompt:
        box_prompt = tuple(float(v) for v in args.box_prompt.split(","))

    result = client.capture_and_segment(
        prompt=args.prompt,
        point_prompts=point_prompts,
        box_prompt=box_prompt,
    )

    folder = save_results(result, args.output_dir, args.prompt)

    print(f"Segmented {result['num_points']} points")
    print(f"Score: {result['score']:.3f}")
    print(f"Saved to: {folder}")

    client.close()


if __name__ == "__main__":
    main()
