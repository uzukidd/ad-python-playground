# ad-python-experiment

![image-20261202143237894](./README.assets/image-20261202143237894.png)

## Dependencies

* OpenPCDet (Optional, if you want to use the model built using OpenPCDet)
* CarLA Client or BeamNG Client

## Quick demo

Download the checkpoint from [Google Drive](https://drive.google.com/file/d/1Jw3YZ6Wgb7feMluCfKlYQ-JtFNlTLx5C/view?usp=sharing) and save it as `model_zoo/pcdet/carla/pointpillar_fintune_30epoches.pth`.

Open CarLA simulator and run the commands to enable all the features: 

```bash
python carla_perception.py --web-preview --web-reconstruct --camera-config configs/camera_nuscenes.yaml --lidar-config configs/lidar_default.yaml --env-config configs/env_default.yaml --kitti-capture-config configs/kitti_capture.yaml --object-detect
```

## Usage

* CarLA

  ```bash
  usage: carla_perception.py [-h] [--host H] [-p P] [-c CONFIG_FILENAME] [-r ROLENAME] [-v | --web-preview] [--web-preview-port PORT]
                             [--camera-config YAML] [--web-road-plane] [--lidar-config YAML] [--env-config YAML] [--gt-config YAML]
                             [--kitti-capture-config YAML] [--object-detect] [--web-reconstruct] [--reconstruction-matrices-dir PATH] [-n] [-e]
  
  options:
    -h, --help            show this help message and exit
    --host H              IP of the host server (default: 127.0.0.1)
    -p P, --port P        TCP port to listen to (default: 2000)
    -c CONFIG_FILENAME, --config-filename CONFIG_FILENAME
                          config filename (*.yaml)
    -r ROLENAME, --rolename ROLENAME
                          rolename of the ego vehicle
    -v, --preview         preview current frame in Open3D
    --web-preview         preview the current point cloud in a local browser
    --web-preview-port PORT
                          browser preview port (default: 8765 with fallback to a free port; 0 always picks a free port)
    --camera-config YAML  attach RGB cameras from a single-camera or rig YAML (requires --web-preview)
    --web-road-plane      offer the road-plane overlay in the Web RGB camera even without KITTI recording
    --lidar-config YAML   attach a LiDAR with this YAML (no LiDAR if omitted)
    --env-config YAML     set the CARLA map, weather, lighting and time of day (optional)
    --gt-config YAML      shared ground-truth rules for preview and KITTI export (default: configs/carla_gt.yaml)
    --kitti-capture-config YAML
                          enable local KITTI recording controls (requires --web-preview and --camera-config)
    --object-detect       enable PointPillar object detection (off by default)
    --web-reconstruct     enable GCPR16 shape reconstruction for car detections in the browser preview
    --reconstruction-matrices-dir PATH
                          override the GCPR16 pretrained matrices directory
    -n, --noisy-lidar     switch to noisy lidar
    -e, --evaluate        evaluate result after finishing replay
  ```
* BeamNG
  * see `main_playground.ipynb` for more details.

## Change log

[2025.4.23] Fixed open3d windows blank screen.
