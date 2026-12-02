# ad-python-experiment

![image-20261202143237894](./README.assets/image-20261202143237894.png)

## Dependencies

* OpenPCDet (Optional, if you want to use the model built using OpenPCDet)
* CarLA Client or BeamNG Client

## Quick demo

Open CarLA simulator and run the commands to enable all the features: 

```bash
python carla_perception.py --web-preview --web-reconstruct  --camera-config configs/camera_nuscenes.yaml
```

## Usage

* CarLA

  ```bash
  usage: carla_perception.py [-h] [--host H] [-p P] [-c CONFIG_FILENAME] [-r ROLENAME] [-v | --web-preview] [--web-preview-port PORT]
                             [--camera-config YAML] [--web-reconstruct] [--reconstruction-matrices-dir PATH] [-n] [-e]
  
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
