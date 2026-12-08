# Camera occlusion in uzukidd/DataGenerator

[中文版](#中文版)

**Finding:** At commit [`6a084f5`][revision], this fork uses the same depth-based eight-corner visibility heuristic as the previously reviewed [Carla-Simulation-Dataset-Generator](carla-dataset-generator-occlusion.md#中文版). The [diff against mmmmaomao/DataGenerator][fork-diff] leaves the occlusion rules and thresholds intact; the change within `point_is_occluded()` extracts NumPy scalars with `.item()` before converting coordinates to `int`.

1. **Match the frame and project the box.** The [RGB and depth cameras][camera-config] share pose, 720×360 resolution, and 90° FOV. [`SynchronyModel.tick()`][sync] matches sensor frame IDs, takes the RGB camera extrinsic, and prefilters both environment objects and actors by horizontal distance from ego (`< 50 m` by default). [`is_visible_by_bbox()`][label] is called for environment objects and for vehicle/walker actors. It [projects the eight corners][projection] and [decodes packed depth into meters][decode]. The depth decoding currently occurs inside `is_visible_by_bbox()`, once per call, not once per frame.
2. **Check the corners.** [`calculate_occlusion_stats()`][test] only tests corners inside the image and strictly within `0 < vertex_depth < MAX_RENDER_DEPTH_IN_METERS` (50 m by default); other corners increment `num_vertices_outside_camera`. [`point_is_occluded()`][test] compares each corner against the four diagonals `(y ± 1, x ± 1)`, skips neighbors outside the image, and returns true only if all tested depth samples are strictly less than `vertex_depth`. There is no instance-ID test or depth tolerance.
3. **Filter and write.** The [default thresholds][thresholds] and [label code][label] require `num_visible_vertices >= 3` and `num_vertices_outside_camera < 5`. Of the retained labels, 6–8 visible corners give `occluded = 0`, 4–5 give `1`, and exactly 3 give `2`. Fewer than 3 yields no label, not `3` (unknown). `truncated = num_vertices_outside_camera / 8`, so it includes points outside the allowed depth range as well as points outside the image. Four corners out of frame and four unobstructed corners can still produce `truncated = 0.5` and `occluded = 1`.

**Export difference:** The fork writes [one camera-derived KITTI label file][save] (`training/kitti_label/`), with `occluded` as [the third field][descriptor] after `type` and `truncated`. The ordinary LiDAR scan is saved separately to `velodyne/`; it does not generate an independent visibility score. `carla_label/` holds a [kinematics descriptor][kinematics], not another occlusion label. The fork [remaps and filters KITTI classes][postprocess] after the corner test; this can remove additional rows without changing `occluded` for retained rows.

## 中文版

**结论：** 在 [`6a084f5`][revision] 中，这个 fork 和上一轮看的 [Carla-Simulation-Dataset-Generator](carla-dataset-generator-occlusion.md#中文版) 一样，用深度图检查 3D 框的 8 个角点，不是按像素面积算遮挡率。[与 mmmmaomao/DataGenerator 上游的 diff][fork-diff] 显示，遮挡规则和阈值没有改变；`point_is_occluded()` 中的变化只是先用 `.item()` 取出 NumPy 标量，再转为整数像素坐标。

1. **对齐与投影。** [RGB/深度相机][camera-config]同位姿、同为 720×360 和 90° FOV。[采集端][sync]按帧 ID 对齐传感器，取 RGB 相机外参，并默认先按物体到自车的水平距离 `< 50 m` 筛选候选。环境物体和车辆/行人 actor 都走 [`is_visible_by_bbox()`][label]：[投影 8 个角点][projection]，把[编码深度解为米][decode]。当前代码在每次调用 `is_visible_by_bbox()` 时解码一次深度图，不是整帧只解码一次。
2. **逐角点判断。** [`calculate_occlusion_stats()`][test] 只检查画面内且满足 `0 < vertex_depth < MAX_RENDER_DEPTH_IN_METERS`（默认 50 m）的角点，其他点记入 `num_vertices_outside_camera`。[`point_is_occluded()`][test] 检查四个对角邻居 `(y ± 1, x ± 1)`，跳过越界邻居；所有有效邻居的深度都严格小于 `vertex_depth` 才判遮挡。没有实例 ID 判断或深度容差。
3. **筛选与分档。** [默认阈值][thresholds]配合[标签逻辑][label]，要求 `num_visible_vertices >= 3` 且 `num_vertices_outside_camera < 5`。6–8 个可见角点写 `0`，4–5 个写 `1`，恰好 3 个写 `2`；少于 3 个不出标签，不写 `3`（未知）。`truncated = num_vertices_outside_camera / 8` 也把超出有效深度范围的角点算在内。即使只有 4 个角点出画、另外 4 个完全没被挡，仍可能写 `truncated = 0.5`、`occluded = 1`。

**与上一项目的输出区别：** 这里[写出的是一套相机可见性决定的 KITTI 标签][save]，位于 `training/kitti_label/`，`occluded` 是 `type`、`truncated` 后的[第三列][descriptor]。普通 LiDAR 点云另存 `velodyne/`，不独立计算遮挡；`carla_label/` 的[描述符][kinematics]是类别、速度、加速度和角速度。fork 在遮挡判断后还会[做 KITTI 类别合并和白名单过滤][postprocess]，可能额外去掉某些行，但不重算保留行的 `occluded`。

[revision]: https://github.com/uzukidd/DataGenerator/tree/6a084f5e9923435a92e032a9d809ab1d51200e63
[fork-diff]: https://github.com/mmmmaomao/DataGenerator/compare/mmmmaomao:23c1cb4...uzukidd:6a084f5
[camera-config]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/configs.yaml#L9-L23
[thresholds]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/configs.yaml#L25-L37
[sync]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/SynchronyModel.py#L181-L204
[label]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/data_utils.py#L56-L140
[projection]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/data_utils.py#L173-L233
[decode]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/image_converter.py#L4-L16
[test]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/data_utils.py#L246-L282
[save]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/DataSave.py#L17-L73
[descriptor]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/data_descriptor.py#L116-L126
[kinematics]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/data_descriptor.py#L128-L159
[postprocess]: https://github.com/uzukidd/DataGenerator/blob/6a084f5e9923435a92e032a9d809ab1d51200e63/generator.py#L40-L58
