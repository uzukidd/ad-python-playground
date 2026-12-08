# Local road planes for CARLA KITTI capture

[中文版](#中文版)

**Scope:** One local road plane per KITTI sample, for OpenPCDet ground-truth database sampling. Neither [uzukidd/DataGenerator's exporter][uzukidd-export] nor the [local KITTI recorder](../kitti_capture/recorder.py#L9-L13) currently exports a plane.

- **Sample the simulated road surface.** CARLA 1.0 offers [`World.ground_projection()` and `World.cast_ray()`][world-rays]. The former casts vertically down and returns the first hit (or `None`), so it can hit a vehicle or another surface instead of the road. The latter returns tagged hits along a segment and [uses a different trace channel][trace-implementation]. Use the returned [`location` and `label`][hit-fields] to select road hits (`carla.CityObjectLabel.Roads`; check tagging on the target map), not an unfiltered first hit. Neither result contains a surface normal. Choose multiple non-collinear samples in a local grid near and ahead of ego, use short vertical windows near the expected road elevation to avoid picking another deck, and fit a plane robustly. On ramps, bumps, intersections, or stacked roads, treat a single plane as a local approximation; reject poorly supported fits rather than emitting a flat fallback.
- **Map-only alternative.** [`get_waypoint()`][map-waypoint] and [waypoint transforms][waypoint-transform] provide OpenDRIVE lane-center location and orientation. They are useful to anchor a sampling grid or approximate the local road when ray hits are unavailable; the lane definition and rendered/collision scene are not the same data source. If fitting from waypoint locations, use points spread laterally as well as longitudinally: a straight series of lane centers is collinear and does not determine a plane. As a sensor-based alternative, [semantic LiDAR][semantic-lidar] reports a semantic tag per return, so road-only points can be fit without relying on an unclassified point cloud. Neither waypoint nor world-ray sampling requires an extra sensor.
- **Write it in the camera frame.** The [OpenPCDet KITTI reader][pcdet-reader] looks for `training/planes/<sample_id>.txt` for training entries, parses `a b c d` from the fourth line, flips the normal when `b > 0`, and normalizes it. The [sampler][pcdet-sampling] uses `a*x + b*y + c*z + d = 0` in **rectified camera coordinates** to place sampled box bottoms on the road. For this repo, transform world hit points using the sample camera's [existing `camera_matrix()`](../kitti_capture/geometry.py#L6-L27) before fitting (`R0_rect` is identity). A flat road `h` meters below a level KITTI camera is `0 -1 0 h`; this is a sanity check, not an assumption to export for sloped or pitched frames. If training without planes, disable `USE_ROAD_PLANE` in the active `gt_sampling` config (e.g. [PointPillar](../cfgs/kitti_models/pointpillar.yaml#L23-L29)): the [reader omits the key if a plane is missing][pcdet-reader], and the [enabled sampler indexes it directly][pcdet-sampling-call].

These are source-verified interfaces; road hit labels and fit quality still need validation on the running CARLA map.

## 中文版

**范围：** 为每条 KITTI 样本配一个局部路平面，供 OpenPCDet 的 GT 数据库采样增强使用。[uzukidd/DataGenerator 的导出器][uzukidd-export]和[本项目的 KITTI 采集器](../kitti_capture/recorder.py#L9-L13)目前都没有输出路平面。

- **优先从仿真路面采点。** CARLA 1.0 的 [`ground_projection()` / `cast_ray()`][world-rays] 可以做向下射线查询。前者只返回第一个命中，车顶等也可能先被打中；后者返回射线段上的带标签命中，[走的是不同的碰撞查询通道][trace-implementation]。利用返回的 [`location` 和 `label`][hit-fields] 筛选道路（如 `carla.CityObjectLabel.Roads`，需在目标地图实测），而不是直接取第一个命中。接口不直接给路面法向量。可以在车身附近和车前的局部网格取多个不共线的路面点，再鲁棒拟合；高架多层路面应把射线限制在当前车道高程附近的短区间。遇到坡度变化、路口或减速带，单平面只是局部近似；拟合不可靠时不要硬填水平面。
- **地图或传感器备选。** [`get_waypoint()`][map-waypoint] 与 [waypoint 位姿][waypoint-transform] 可给出 OpenDRIVE 车道中心位置和朝向，适合做采样参考或近似平面，但不是实际场景的碰撞面。如果用 waypoint 位置拟合，要同时有纵向和横向采样：直道上一串车道中心点共线，定不出平面。也能用[语义 LiDAR][semantic-lidar]拿道路类点再拟合。地图和世界射线方案都不需要额外传感器。
- **导出时转换到相机坐标。** [OpenPCDet][pcdet-reader] 从 `training/planes/<样本编号>.txt` 的第 4 行读 `a b c d`，若 `b > 0` 就整体反号，再归一化。[采样增强][pcdet-sampling]使用**校正相机坐标系**里的 `a*x + b*y + c*z + d = 0` 将粘贴框的底部落在路上。本项目可复用[样本相机的 `camera_matrix()`](../kitti_capture/geometry.py#L6-L27)把世界点变换后再拟合（`R0_rect` 是单位矩阵）。平路、相机水平且离地 `h` 时，`0 -1 0 h` 可用来验算，不能代替坡道上的测量。如果不生成平面，就在实际使用的 `gt_sampling` 配置（如 [PointPillar](../cfgs/kitti_models/pointpillar.yaml#L23-L29)）关闭 `USE_ROAD_PLANE`；[读取器][pcdet-reader]在缺文件时不设置该键，而[启用该功能的采样器][pcdet-sampling-call]会直接取键。

以上为源码核对；路面命中标签和拟合质量还需要在实际 CARLA 地图上验证。

[uzukidd-export]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/DataSave.py#L17-L32
[world-rays]: https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/world.yml#L874-L918
[trace-implementation]: https://github.com/carla-simulator/carla/blob/1.0/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Util/RayTracer.cpp#L15-L62
[hit-fields]: https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/carla/src/World.cpp#L353-L356
[map-waypoint]: https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/map.yml#L260-L280
[waypoint-transform]: https://github.com/carla-simulator/carla/blob/1.0/Docs/core_map.md#L60-L69
[semantic-lidar]: https://github.com/carla-simulator/carla/blob/1.0/Docs/ref_sensors.md#L838-L849
[pcdet-reader]: https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/pcdet/datasets/kitti/kitti_dataset.py#L113-L129
[pcdet-sampling]: https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/pcdet/datasets/augmentor/database_sampler.py#L152-L167
[pcdet-sampling-call]: https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/pcdet/datasets/augmentor/database_sampler.py#L370-L375
