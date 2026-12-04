@echo off
setlocal
pushd "%~dp0.." || exit /b 1
python carla_perception.py --web-preview --lidar-config configs/lidar_default.yaml --camera-config configs/camera_nuscenes.yaml --kitti-capture-config configs/kitti_capture.yaml %*
set "result=%ERRORLEVEL%"
popd
exit /b %result%
