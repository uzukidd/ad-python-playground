#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python carla_perception.py --web-preview \
  --camera-config configs/camera_nuscenes.yaml \
  --kitti-capture-config configs/kitti_capture.yaml "$@"
