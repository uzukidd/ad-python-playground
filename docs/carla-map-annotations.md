# CARLA map-element annotations

[中文版](#中文版)

## Summary

CARLA exposes several different annotation layers. They should not be treated as one unified ground-truth database:

- **OpenDRIVE/map vectors:** roads, road sections, lanes, lane centerlines, lane type, width, direction, lane markings, topology, junction membership, crosswalk polygons, landmarks, and georeferencing.
- **Static scene geometry:** semantic-tagged `EnvironmentObject` instances and level bounding boxes for buildings, vegetation, poles, traffic signs/lights, roads, sidewalks, guardrails, road lines, terrain, and related classes.
- **Dynamic actors and controls:** actor transforms/bounding boxes, traffic-light state/timing, traffic-sign trigger/affected lanes, and actor IDs.
- **Per-pixel/per-return sensor labels:** semantic and instance segmentation cameras, semantic LiDAR, depth, and ray-cast hit labels.

CARLA 1.0 official documentation: [map and OpenDRIVE APIs](https://github.com/carla-simulator/carla/blob/1.0/Docs/core_map.md), [map Python API](https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/map.yml), [world Python API](https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/world.yml), [sensor reference](https://github.com/carla-simulator/carla/blob/1.0/Docs/ref_sensors.md), and [semantic label enum](https://github.com/carla-simulator/carla/blob/1.0/LibCarla/source/carla/rpc/ObjectLabel.h).

## What can be obtained directly

| Element | CARLA source/API | Available annotation | Representation / caveat |
|---|---|---|---|
| Road network | `Map.get_roads()`, `get_road()`, `Road.get_sections()`, `LaneSection.get_lanes()` | Road/section/lane hierarchy, IDs, successor/adjacent/connecting relationships, lane type, length, `s_start`, level flag, sampled transforms | Vector/OpenDRIVE semantics; not a rendered pixel mask. |
| Lane center and pose | `Map.get_waypoint()`, `generate_waypoints()`, `Lane.get_waypoints(distance)`, `get_transform_at(s)` | Centerline samples, world transform, `road_id`, `section_id`, `lane_id`, `s`, `junction_id`, `is_junction`, `is_rht`, lane width/type/change permissions | Good for lane centerline and local road geometry; `get_waypoint(project_to_road=True)` projects to the nearest lane center. |
| Lane cross-section | `Road.get_waypoints_at(s)` | One waypoint per selected lane at the same longitudinal distance | Useful for lane boundaries/width and road cross-sections; sample across multiple `s` values. |
| Lane markings | `Waypoint.left_lane_marking`, `.right_lane_marking` | Marking type, color, width, lane-change permission | Marking metadata, not a pixel-perfect painted-line mask; use semantic camera `RoadLines` for image masks. |
| Junctions | `Map.get_junctions()`, `get_junction_by_id()`, `Waypoint.get_junction()`, `Junction.get_waypoints()` | Junction ID, bounding box, lane entry/exit waypoint pairs, connecting/adjacent/entry/exit roads | Junction geometry is map/OpenDRIVE-level; the junction bbox is not a full drivable-area polygon. |
| Crosswalks | `Map.get_crosswalks()` | Polygon vertices as a flat location list; repeated first point separates polygons | Directly available only where the OpenDRIVE map defines them. |
| Road/geo reference | `Map.to_opendrive()`, `save_to_disk()`, `get_georeference()`, `get_geoprojection()`, `transform_to_geolocation()` | Original OpenDRIVE XML and geographic transform metadata | Best source for complete road definitions; parse XML if lane-level attributes beyond the Python wrappers are needed. |
| Road landmarks | `Map.get_all_landmarks()`, `get_all_landmarks_of_type()`, `Waypoint.get_landmarks()` | OpenDRIVE ID/name/type/subtype, road ID, `s`, lateral `t`, transform, dimensions, orientation, value/unit/text, dynamic flag, affected lane ranges | Represents regulatory landmarks/signals; actual visible meshes are separate scene objects/actors. |
| Traffic signs | `World.get_traffic_sign()`, sign actor methods | Actor transform, trigger volume, OpenDRIVE ID, stop waypoints, affected lane waypoints | Sign actor and OpenDRIVE landmark IDs are related but should not be assumed interchangeable without checking the map. |
| Traffic lights | `World.get_traffic_light()`, `get_traffic_lights_in_junction()`, actor methods | Actor transform, state, pole/group index, OpenDRIVE ID, trigger volume, green/yellow/red timing | State is dynamic and read according to the last simulator tick. |
| Static map objects | `World.get_environment_objects(CityObjectLabel.*)` | `EnvironmentObject.id`, name, semantic tag, transform, world bounding box | Good 3D object-level labels for static geometry; mesh components may represent one logical object and need grouping by name. |
| Static level boxes | `World.get_level_bbs(CityObjectLabel.*)` | World-space bounding boxes filtered by semantic tag | Boxes can be coarse and do not necessarily correspond one-to-one with an instance. |
| Road surface hit | `World.ground_projection()`, `project_point()`, `cast_ray()` | Hit location and `CityObjectLabel` | No surface normal in `LabelledPoint`; fit a plane/mesh from multiple road-tagged hits. `ground_projection()` returns the first downward hit, so filter/validate the label. |
| Semantic image | `sensor.camera.semantic_segmentation` | Per-pixel semantic class | Red channel is the semantic tag. Useful for `Roads`, `Sidewalks`, `RoadLines`, `TrafficLight`, `TrafficSigns`, `Ground`, `GuardRail`, etc. |
| Instance image | `sensor.camera.instance_segmentation` | Per-pixel semantic class plus engine instance ID | The encoded ID is an engine ID truncated to 16 bits and is not Python `actor.id`; it may wrap after 65535 actors. |
| Semantic LiDAR | `sensor.lidar.ray_cast_semantic` | Per-return XYZ, incidence cosine, hit object index, semantic tag | `object_idx` is the CARLA actor ID for dynamic actors when available; static geometry may have no actor ID and only a semantic tag. |
| Depth | `sensor.camera.depth` | Per-pixel planar camera-axis depth, packed in RGB | Geometry/visibility aid, not a class label. |
| Generic geometry hit | `World.cast_ray()` | Ordered `LabelledPoint` hits with location and semantic label | Useful for road, guardrail, building, etc. surface sampling; query channel and map collision geometry affect results. |

## Semantic classes available in CARLA 1.0

The official `CityObjectLabel` enum includes: `Roads`, `Sidewalks`, `Buildings`, `Walls`, `Fences`, `Poles`, `TrafficLight`, `TrafficSigns`, `Vegetation`, `Terrain`, `Sky`, `Pedestrians`, `Rider`, `Car`, `Truck`, `Bus`, `Train`, `Motorcycle`, `Bicycle`, `Static`, `Dynamic`, `Other`, `Water`, `RoadLines`, `Ground`, `Bridge`, `RailTrack`, `GuardRail`, and `Rock` ([enum source](https://github.com/carla-simulator/carla/blob/1.0/LibCarla/source/carla/rpc/ObjectLabel.h)). The semantic camera maps these tags to pixels; semantic LiDAR returns the tag per ray hit. Exact availability and tagging quality are map/asset dependent.

## Recommended annotation products for this project

1. **Lane-vector file:** sampled waypoints with `road_id`, `section_id`, `lane_id`, `s`, lane type, width, left/right marking metadata, junction ID, and world transform.
2. **Static-object file:** `EnvironmentObject` records with semantic class, instance ID, name, transform, and 3D bounding box; merge `_SM_<n>` mesh components when they belong to one logical object.
3. **Traffic-control file:** traffic-light/sign actor state plus OpenDRIVE landmark ID, trigger volume, stop waypoints, and affected lanes.
4. **Per-camera semantic/instance masks:** semantic segmentation and instance segmentation frames synchronized to RGB/depth; retain raw encoded IDs and the simulator frame ID.
5. **Per-LiDAR semantic file:** XYZ, incidence cosine, object index, semantic tag, and simulator frame ID.
6. **Road geometry file:** either road-tagged ray samples plus fitted local plane, or sampled lane/road vectors. A KITTI `planes/<id>.txt` file is a local camera-coordinate plane, not a complete road annotation.

## Limitations to account for

- OpenDRIVE lane geometry and rendered collision/mesh geometry are related but not identical. Use ray hits or semantic sensors when the exact visible surface matters.
- `EnvironmentObject` is static map geometry; spawned actors such as vehicles, pedestrians, traffic signs, and traffic lights use the actor APIs and snapshots instead.
- Static semantic LiDAR returns may have a semantic tag but no usable actor instance ID. Instance segmentation camera IDs are not Python actor IDs.
- Crosswalk polygons are only present when defined by the map's OpenDRIVE data.
- A single plane is only a local approximation on slopes, junctions, bumps, ramps, or stacked roads.
- Large/world-partition maps may stream geometry in and out. Waypoint/OpenDRIVE queries can still describe the full road definition while sensors only see loaded geometry.

## 中文版

### 总结

CARLA 的地图标定不是单一格式，而是几层数据：

- **OpenDRIVE / 地图矢量：** 道路、道路段、车道、车道中心线、车道类型、宽度、方向、车道线、拓扑、路口、人行横道、地理参考。
- **静态场景几何：** 带语义标签的 `EnvironmentObject` 和地图级包围盒，可覆盖建筑、植被、电线杆、交通标志/信号灯、道路、人行道、护栏、道路标线、地形等。
- **动态对象和控制状态：** Actor 位姿/包围盒、信号灯状态和时序、交通标志触发区及影响车道、Actor ID。
- **像素/点级标注：** 语义分割、实例分割、深度、语义 LiDAR、射线命中标签。

### 可直接获得的内容

- **车道级：** `get_waypoint()`、`generate_waypoints()`、`Road.get_waypoints()` 可以获得世界坐标中心线采样、`road_id`、`section_id`、`lane_id`、`s`、车道类型、宽度、是否在路口、左右车道线元数据、车道变换权限。
- **道路拓扑：** `get_topology()`、`Road/LaneSection/Lane` 对象能获得前后继、相邻、连接道路和车道关系。
- **路口：** `get_junctions()` 和 `Junction.get_waypoints()` 能得到路口 ID、包围盒以及各车道的入口/出口 waypoint；它不是完整的可行驶区域多边形。
- **人行横道：** `get_crosswalks()` 返回 OpenDRIVE 定义的人行横道多边形顶点，首点重复用于分隔不同多边形。
- **交通设施：** `Landmark` 提供 OpenDRIVE ID、类型/子类型、位置、朝向、宽高、限速等 value/unit、影响车道范围；交通标志还提供 stop waypoint 和 affected lane waypoint；信号灯提供状态、组/杆索引和绿黄红时序。
- **静态物体：** `get_environment_objects(CityObjectLabel.X)` 可获得实例 ID、名字、语义标签、位姿和 3D 包围盒；`get_level_bbs()` 可获得按语义类别过滤的地图级包围盒。
- **路面：** `ground_projection()`、`project_point()`、`cast_ray()` 返回带语义标签的命中位置，可筛选 `Roads` 后拟合路面平面；接口不直接返回法向量。
- **语义相机：** 每个像素有语义类别，可直接生成道路、人行道、道路标线、交通灯、交通标志、地面、护栏等 mask。
- **实例相机：** 每像素有语义类别和实例 ID，但该 ID 是引擎内部 16 位 ID，不是 Python `actor.id`，并可能回绕。
- **语义 LiDAR：** 每个回波有 XYZ、入射余弦、命中对象索引和语义类别；静态几何可能只有类别，没有可用实例 ID。
- **深度相机：** 每像素有相机前向轴深度，适合可见性、投影和遮挡估计，不是类别标注。

### 针对本项目的推荐输出

1. `lane_vectors`：按采样 waypoint 保存道路/车道 ID、`s`、车道类型、宽度、左右车道线、路口 ID 和世界位姿。
2. `static_objects`：保存静态物体类别、实例 ID、名字、位姿和 3D 框；同一逻辑物体的 `_SM_<n>` 网格组件可以合并。
3. `traffic_controls`：保存交通标志/信号灯状态、OpenDRIVE ID、触发区、停车 waypoint 和影响车道。
4. 每个相机保存同步的 RGB、语义分割、实例分割和深度帧。
5. 每帧 LiDAR 保存 XYZ、入射余弦、对象索引、语义类别和 CARLA frame ID。
6. 保存路面射线点和局部平面；KITTI 的 `planes/<id>.txt` 只表示一帧相机坐标系下的局部平面，不等于完整道路标注。

### 主要限制

- OpenDRIVE 车道几何与渲染/碰撞几何相关但不完全相同；需要精确可见表面时，应使用射线或语义传感器。
- `EnvironmentObject` 是静态地图几何；车辆、行人、交通标志和信号灯等动态对象要从 Actor 和 snapshot 获取。
- 静态语义 LiDAR 可能没有实例 ID；实例相机 ID 不能直接与 Python `actor.id` 对照。
- 人行横道只有在地图的 OpenDRIVE 中定义时才会返回。
- 坡道、路口、减速带、高架上下层不能用一张全局水平面准确表示；单平面只能作为局部近似。
- World Partition 大地图可能只加载部分场景。waypoint/OpenDRIVE 查询可以覆盖完整道路定义，但传感器只能看到当前加载的几何。

## Primary sources

- [CARLA 1.0 map and OpenDRIVE documentation](https://github.com/carla-simulator/carla/blob/1.0/Docs/core_map.md)
- [CARLA 1.0 map Python API](https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/map.yml)
- [CARLA 1.0 world Python API](https://github.com/carla-simulator/carla/blob/1.0/PythonAPI/docs/world.yml)
- [CARLA 1.0 sensor reference](https://github.com/carla-simulator/carla/blob/1.0/Docs/ref_sensors.md)
- [CARLA 1.0 semantic label enum](https://github.com/carla-simulator/carla/blob/1.0/LibCarla/source/carla/rpc/ObjectLabel.h)
- [CARLA 1.0 semantic LiDAR implementation](https://github.com/carla-simulator/carla/blob/1.0/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/RayCastSemanticLidar.cpp)
