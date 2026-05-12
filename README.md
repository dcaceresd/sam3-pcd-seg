# sam3-pcd-seg

ZMQ client-server for Orbbec camera capture + SAM3 segmentation with 3D point cloud projection.

## Architecture

```
Client (lightweight)          Server (GPU)
  prompt + optional    --->    Capture frame from Orbbec
  spatial prompts              Run SAM3 inference
                               Project mask to 3D
  mask, bbox, points   <---    Return results
```

## Quick Start

### Server (requires GPU + camera)

```bash
# Orbbec camera via pyorbbecsdk (default, no ROS2 needed)
python -m sam3_pcd_seg

# ROS2 topics (requires rclpy + cv_bridge)
python -m sam3_pcd_seg --camera_backend ros2

# RealSense direct capture
python -m sam3_pcd_seg --camera_backend realsense
```

### Client (no GPU needed)

```python
from sam3_pcd_seg.client import SAM3Client

client = SAM3Client("localhost", 5557)

# Basic text prompt
result = client.capture_and_segment("box")
print(f"Segmented {result['num_points']} points")

# With point prompts
result = client.capture_and_segment("cup", point_prompts=[[320, 240]])

# With box prompt
result = client.capture_and_segment("box", box_prompt=[100, 100, 400, 400])

# Access results
mask = result["mask"]        # (H, W) float32
bbox = result["bbox"]        # [x1, y1, x2, y2]
score = result["score"]      # float
points = result["points"]    # (N, 3) float32
colors = result["colors"]    # (N, 3) float32
```

### Send pre-captured images

```python
result = client.segment_image(
    rgb=rgb_array,          # (H, W, 3) uint8 BGR
    depth=depth_array,      # (H, W) uint16 mm
    intrinsics={
        "color_fx": 615.0, "color_fy": 615.0,
        "color_cx": 320.0, "color_cy": 240.0,
        "depth_fx": 615.0, "depth_fy": 615.0,
        "depth_cx": 320.0, "depth_cy": 240.0,
    },
    prompt="box",
)
```

## API Reference

### Server Actions

| Action | Description |
|--------|-------------|
| `capture_segment` | Capture frame from camera + run SAM3 |
| `segment_image` | Segment an image sent by the client |
| `health` | Health check |
| `metadata` | Server info (model, device, etc.) |

### Client Methods

| Method | Description |
|--------|-------------|
| `capture_and_segment(prompt, ...)` | Capture + segment in one call |
| `segment_image(rgb, depth, intr, prompt, ...)` | Segment pre-captured image |
| `health_check()` | Returns `True` if server is up |
| `get_metadata()` | Returns server metadata dict |

### Save results to disk

```bash
python -m sam3_pcd_seg.save_results "box"
python -m sam3_pcd_seg.save_results "cup" --output-dir ./results
python -m sam3_pcd_seg.save_results "box" --point-prompts 320,240
python -m sam3_pcd_seg.save_results "box" --box-prompt 100,100,400,400
```

Each run creates a timestamped folder containing:
- `segmentation.png` — RGB image with green mask overlay
- `mask.png` — raw binary mask
- `points.ply` — 3D point cloud (viewable in MeshLab/CloudCompare)
- `points.npy` / `colors.npy` — raw numpy arrays
- `metadata.json` — bbox, score, timing info

## Dependencies

- Server: `torch`, `transformers`, `opencv-python`, `open3d`, `pyzmq`, `msgpack`, `msgpack-numpy`
- Client: `pyzmq`, `msgpack`, `msgpack-numpy`, `numpy`
- Camera: `pyorbbecsdk2` (default, no ROS2), or `pyrealsense2`, or ROS2 + `cv_bridge` (optional)
