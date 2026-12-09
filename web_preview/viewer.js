"use strict";

const canvas = document.querySelector("#viewer");
const channel = document.querySelector("#channel");
const status = document.querySelector("#status");
const showLabels = document.querySelector("#show-labels");
const reconstructionControl = document.querySelector("#reconstruction-control");
const showReconstruction = document.querySelector("#show-reconstruction");
const trackingControl = document.querySelector("#tracking-control");
const orthographic = document.querySelector("#orthographic");
const laneNearbyControl = document.querySelector("#lane-nearby-control");
const laneRoadControl = document.querySelector("#lane-road-control");
const laneCurrentControl = document.querySelector("#lane-current-control");
const laneStatus = document.querySelector("#lane-status");
const labelOverlay = document.querySelector("#box-labels");
const annotationDecoder = new TextDecoder("utf-8", {fatal: true});
const perspectiveSlope = Math.tan(Math.PI / 8);
const nearW = 0.05;

const boxEdges = [
  0, 1, 1, 2, 2, 3, 3, 0,
  4, 5, 5, 6, 6, 7, 7, 4,
  0, 4, 1, 5, 2, 6, 3, 7,
];

function boxCorners(boxes, i, corners) {
  const x = boxes[i], y = boxes[i + 1], z = boxes[i + 2];
  const hx = boxes[i + 3] / 2, hy = boxes[i + 4] / 2, hz = boxes[i + 5] / 2;
  const c = Math.cos(boxes[i + 6]), s = Math.sin(boxes[i + 6]);
  for (let corner = 0; corner < 8; corner++) {
    const dx = corner % 4 === 0 || corner % 4 === 3 ? -hx : hx;
    const dy = corner % 4 < 2 ? -hy : hy;
    const offset = corner * 3;
    corners[offset] = x + c * dx - s * dy;
    corners[offset + 1] = y + s * dx + c * dy;
    corners[offset + 2] = z + (corner < 4 ? -hz : hz);
  }
}

function boxLines(boxes) {
  const result = new Float32Array(boxes.length / 7 * boxEdges.length * 3);
  const corners = new Float32Array(8 * 3);
  let out = 0;
  for (let i = 0; i < boxes.length; i += 7) {
    boxCorners(boxes, i, corners);
    for (const corner of boxEdges) {
      const offset = corner * 3;
      result[out++] = corners[offset];
      result[out++] = corners[offset + 1];
      result[out++] = corners[offset + 2];
    }
  }
  return result;
}

function trackLines(tracks) {
  if (!Array.isArray(tracks)) return new Float32Array(0);
  const vertices = [];
  for (const track of tracks) {
    if (!Array.isArray(track) || !Number.isInteger(track[0])) continue;
    const xyz = track[1];
    if (!Array.isArray(xyz) || xyz.length < 6 || xyz.length % 3 || !xyz.every(Number.isFinite)) continue;
    // GL.LINES consumes pairs, so duplicate shared endpoints within each track only.
    for (let i = 0; i + 5 < xyz.length; i += 3) {
      vertices.push(xyz[i], xyz[i + 1], xyz[i + 2], xyz[i + 3], xyz[i + 4], xyz[i + 5]);
    }
  }
  return new Float32Array(vertices);
}

// Every vertex of a triangle gets the same shade. Use two-sided lighting so
// winding changes from the LiDAR coordinate convention don't darken a mesh.
function meshShades(vertices) {
  const shades = new Float32Array(vertices.length / 3);
  for (let i = 0; i < vertices.length; i += 9) {
    const ax = vertices[i + 3] - vertices[i], ay = vertices[i + 4] - vertices[i + 1];
    const az = vertices[i + 5] - vertices[i + 2];
    const bx = vertices[i + 6] - vertices[i], by = vertices[i + 7] - vertices[i + 1];
    const bz = vertices[i + 8] - vertices[i + 2];
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const norm = Math.hypot(nx, ny, nz);
    const light = norm > 0 ? Math.abs(0.36 * nx - 0.48 * ny + 0.80 * nz) / norm : 0;
    const shade = 0.42 + 0.58 * light;
    const vertex = i / 3;
    shades[vertex] = shades[vertex + 1] = shades[vertex + 2] = shade;
  }
  return shades;
}

function run(channels, response) {
  const gl = canvas.getContext("webgl");
  if (!gl) throw new Error("WebGL is unavailable. Check browser graphics settings.");

  function shader(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader));
    }
    return shader;
  }

  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `
    attribute vec3 point;
    attribute float faceShade;
    varying mediump float surfaceShade;
    uniform vec3 target, right, up, back;
    uniform vec3 scale;
    uniform float pointSize, inverseDistance, nearClipW;
    void main() {
      vec3 p = point - target;
      float cameraDepth = dot(p, back);
      vec2 xy = vec2(dot(p, right), dot(p, up)) * scale.xy;
      if (inverseDistance > 0.0) {
        // Normalized perspective clip coordinates with an infinite far plane.
        float w = 1.0 - cameraDepth * inverseDistance;
        gl_Position = vec4(xy, w - 2.0 * nearClipW, w);
      } else {
        gl_Position = vec4(xy, -cameraDepth * scale.z, 1.0);
      }
      gl_PointSize = pointSize;
      surfaceShade = faceShade;
    }
  `));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
    precision mediump float;
    varying mediump float surfaceShade;
    uniform vec3 layerColor;
    uniform float layerOpacity;
    void main() {
      gl_FragColor = vec4(layerColor * surfaceShade, layerOpacity);
    }
  `));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  gl.useProgram(program);

  const uniforms = {};
  for (const name of ["target", "right", "up", "back", "scale", "pointSize", "layerColor", "layerOpacity", "inverseDistance", "nearClipW"]) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  const point = gl.getAttribLocation(program, "point");
  const faceShade = gl.getAttribLocation(program, "faceShade");
  gl.enableVertexAttribArray(point);
  gl.vertexAttrib1f(faceShade, 1);
  gl.clearColor(0.067, 0.098, 0.141, 1);

  function layer(id, mode, color) {
    return {toggle: document.getElementById(id), mode, color, buffer: gl.createBuffer(), count: 0};
  }
  const pointsLayer = layer("show-points", gl.POINTS, [102, 207, 255]);
  const gtLayer = layer("show-gt", gl.LINES, [113, 233, 153]);
  const predLayer = layer("show-pred", gl.LINES, [255, 172, 86]);
  const tracksLayer = layer("show-tracks", gl.LINES, [41, 226, 209]);
  const meshLayer = layer("show-reconstruction", gl.TRIANGLES, [170, 144, 220]);
  const meshShadeBuffer = gl.createBuffer();
  const laneLayer = layer("show-lanes", gl.TRIANGLES, [105, 133, 168]);
  const roadLayer = layer("show-current-road", gl.TRIANGLES, [91, 158, 255]);
  const currentLaneLayer = layer("show-current-lane", gl.TRIANGLES, [81, 240, 165]);
  const layers = [pointsLayer, gtLayer, predLayer, tracksLayer];
  const laneLayers = [laneLayer, roadLayer, currentLaneLayer];
  const laneEnabled = response.headers.get("X-Lane-GT-Enabled") === "1";
  const showMap = () => laneEnabled && laneLayers.some(({toggle}) => toggle.checked);
  for (const {toggle} of laneLayers) toggle.addEventListener("change", () => {
    updateLaneStatus();
    draw();
  });
  for (const {toggle} of layers) toggle.addEventListener("change", draw);
  showLabels.addEventListener("change", draw);
  orthographic.addEventListener("change", draw);

  let egoLane = null;

  function updateLaneStatus() {
    laneStatus.hidden = !showMap();
    laneStatus.textContent = egoLane
      ? `Ego · Road ${egoLane[0]} · Section ${egoLane[1]} · Lane ${egoLane[2]}`
      : "Ego · No driving lane";
  }

  function uploadLaneLayers(map) {
    egoLane = map?.ego_lane ?? null;
    const groundZ = map?.ground_z;
    const nearby = [], road = [], current = [];
    for (const lane of Number.isFinite(groundZ) ? map.lanes ?? [] : []) {
      if (!Array.isArray(lane.key) || lane.key.length !== 3 || !Array.isArray(lane.vertices) ||
          lane.vertices.length % 9 !== 0 || !lane.vertices.every(Number.isFinite)) continue;
      const onCurrentRoad = egoLane && lane.key[0] === egoLane[0];
      const onCurrentLane = onCurrentRoad && lane.key.every((id, i) => id === egoLane[i]);
      const base = onCurrentRoad ? road : nearby;
      for (let i = 0; i < lane.vertices.length; i += 3) {
        const x = lane.vertices[i], y = lane.vertices[i + 1];
        base.push(x, y, groundZ);
        if (onCurrentLane) current.push(x, y, groundZ);
      }
    }
    uploadLayer(laneLayer, new Float32Array(nearby));
    uploadLayer(roadLayer, new Float32Array(road));
    uploadLayer(currentLaneLayer, new Float32Array(current));
    updateLaneStatus();
  }

  function boxLabelGroup(id, layer, direction) {
    return {element: document.getElementById(id), layer, direction, boxes: new Float32Array(0)};
  }
  const gtLabels = boxLabelGroup("gt-labels", gtLayer, -1);
  const predLabels = boxLabelGroup("pred-labels", predLayer, 1);
  const boxLabelGroups = [gtLabels, predLabels];

  const defaultYaw = -Math.PI / 2 + 0.35;
  const defaultPitch = 0.55;
  let yaw = defaultYaw, pitch = defaultPitch;
  let center = [0, 0, 0], span = 40, fitted = false;
  let target = center.slice(), halfSpan = span;

  function axes() {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    return {right: [-s, c, 0], up: [-sp * c, -sp * s, cp], back: [cp * c, cp * s, sp]};
  }

  function updateBoxLabels(group, boxes, annotations) {
    group.boxes = boxes;
    const nodes = group.element.children;
    while (nodes.length > annotations.length) group.element.lastElementChild.remove();
    annotations.forEach(([name, score], i) => {
      let node = nodes[i];
      if (!node) {
        node = document.createElement("span");
        node.className = "box-label";
        group.element.append(node);
      }
      let text = name;
      if (group.direction < 0) {
        text += " · GT";
      } else if (Number.isFinite(score)) {
        text += score >= 0 && score <= 1 ? ` · ${(score * 100).toFixed(1)}%` : ` · score ${score.toFixed(2)}`;
      }
      if (node.textContent !== text) node.textContent = text;
    });
  }

  const labelCorners = new Float32Array(24);

  function positionBoxLabels(right, up, back, scaleX, scaleY, depth, inverseDistance) {
    labelOverlay.hidden = !showLabels.checked;
    if (labelOverlay.hidden) return;
    for (const {element, layer, direction, boxes} of boxLabelGroups) {
      element.hidden = !layer.toggle.checked;
      if (element.hidden) continue;
      for (let i = 0; i < boxes.length; i += 7) {
        const node = element.children[i / 7];
        boxCorners(boxes, i, labelCorners);
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        let insideDepth = 0;
        for (let corner = 0; corner < labelCorners.length; corner += 3) {
          const dx = labelCorners[corner] - target[0];
          const dy = labelCorners[corner + 1] - target[1];
          const dz = labelCorners[corner + 2] - target[2];
          const z = dx * back[0] + dy * back[1] + dz * back[2];
          const w = 1 - z * inverseDistance;
          if (inverseDistance ? w < nearW : Math.abs(z) > depth) continue;
          insideDepth++;
          const x = (dx * right[0] + dy * right[1] + dz * right[2]) * scaleX / w;
          const y = (dx * up[0] + dy * up[1] + dz * up[2]) * scaleY / w;
          minX = Math.min(minX, x);
          maxX = Math.max(maxX, x);
          minY = Math.min(minY, y);
          maxY = Math.max(maxY, y);
        }
        const edgeY = direction < 0 ? minY : maxY;
        node.hidden = insideDepth !== 8 || minX > 1 || maxX < -1 || Math.abs(edgeY) > 1;
        if (!node.hidden) {
          const x = (Math.max(-1, minX) + Math.min(1, maxX)) / 2;
          node.style.left = `${(1 + x) * 50}%`;
          node.style.top = `${(1 - edgeY) * 50}%`;
        }
      }
    }
  }

  function draw() {
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(canvas.clientWidth * pixelRatio));
    const height = Math.max(1, Math.round(canvas.clientHeight * pixelRatio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const {right, up, back} = axes();
    const unit = Math.min(width, height) / halfSpan;
    const scaleX = unit / width, scaleY = unit / height;
    // Match orthographic scale at the orbit target when switching projection.
    const inverseDistance = orthographic.checked ? 0 : perspectiveSlope / halfSpan;
    const depth = span * 4 + Math.hypot(...target.map((v, i) => v - center[i]));
    gl.uniform3fv(uniforms.target, target);
    gl.uniform3fv(uniforms.right, right);
    gl.uniform3fv(uniforms.up, up);
    gl.uniform3fv(uniforms.back, back);
    gl.uniform3f(uniforms.scale, scaleX, scaleY, 1 / depth);
    gl.uniform1f(uniforms.inverseDistance, inverseDistance);
    gl.uniform1f(uniforms.nearClipW, nearW);
    gl.uniform1f(uniforms.pointSize, 2 * pixelRatio);
    if (showMap()) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.DEPTH_TEST);
      // Blend the highlight over the base road at the same height.
      gl.depthFunc(gl.LEQUAL);
      laneLayers.forEach((layer, index) => {
        if (layer.toggle.checked && layer.count) drawLayer(layer, [0.32, 0.49, 0.68][index]);
      });
      gl.depthFunc(gl.LESS);
      // The display plane can cross vehicle meshes. Keep their depth pass independent.
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
    }
    if (!reconstructionControl.hidden && showReconstruction.checked && meshLayer.count) {
      gl.bindBuffer(gl.ARRAY_BUFFER, meshShadeBuffer);
      gl.vertexAttribPointer(faceShade, 1, gl.FLOAT, false, 0, 0);
      gl.enableVertexAttribArray(faceShade);
      gl.enable(gl.DEPTH_TEST);
      drawLayer(meshLayer);
      gl.disable(gl.DEPTH_TEST);
      gl.disableVertexAttribArray(faceShade);
    }
    // Keep points, box outlines, and tracks inspectable over mesh surfaces.
    for (const layer of layers) if (layer.toggle.checked && layer.count) drawLayer(layer);
    positionBoxLabels(right, up, back, scaleX, scaleY, depth, inverseDistance);
  }

  function drawLayer({mode, color, buffer, count}, opacity = 1) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.vertexAttribPointer(point, 3, gl.FLOAT, false, 0, 0);
    gl.uniform3f(uniforms.layerColor, color[0] / 255, color[1] / 255, color[2] / 255);
    gl.uniform1f(uniforms.layerOpacity, opacity);
    gl.drawArrays(mode, 0, count);
  }

  function resetView(top = false) {
    if (top) orthographic.checked = true;
    target = center.slice();
    halfSpan = span;
    yaw = top ? -Math.PI / 2 : defaultYaw;
    pitch = top ? Math.PI / 2 : defaultPitch;
    draw();
  }

  function updateMesh(vertices) {
    meshLayer.count = vertices.length / 3;
    if (!meshLayer.count) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, meshLayer.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, meshShadeBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, meshShades(vertices), gl.DYNAMIC_DRAW);
  }

  const confidence = document.getElementById("min-confidence");
  const confidenceValue = document.getElementById("confidence-value");
  const noBoxes = new Float32Array(0);
  let editingConfidence = false, applyingConfidence = false;

  function showConfidence() {
    confidenceValue.value = `${Number(confidence.valueAsNumber.toFixed(6))}%`;
  }

  function syncConfidence(response) {
    const value = response.headers.get("X-Min-Confidence");
    if (value === null) return;
    confidence.disabled = applyingConfidence;
    if (!editingConfidence && !applyingConfidence) {
      confidence.value = Number(value) * 100;
      showConfidence();
    }
  }

  function uploadLayer(layer, vertices) {
    layer.count = vertices.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
  }

  confidence.addEventListener("input", () => {
    editingConfidence = true;
    showConfidence();
  });

  function clearPredictionLayers() {
    predLayer.count = 0;
    tracksLayer.count = 0;
    updateBoxLabels(predLabels, noBoxes, []);
  }

  confidence.addEventListener("change", async () => {
    if (applyingConfidence) return;
    editingConfidence = false;
    applyingConfidence = true;
    confidence.disabled = true;
    invalidateFrameRequest();
    clearPredictionLayers();
    draw();
    status.textContent = "Applying confidence threshold…";
    try {
      const response = await fetch("/api/confidence", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({threshold: confidence.valueAsNumber / 100}),
        signal: AbortSignal.timeout(5000),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
    } catch (error) {
      status.textContent = `Could not update confidence (${error.message})`;
    } finally {
      applyingConfidence = false;
      confidence.disabled = false;
      poll();
    }
  });

  function updateFrame(points, gtBoxes, predBoxes, annotations, meshVertices) {
    updateMesh(meshVertices);
    updateBoxLabels(gtLabels, gtBoxes, annotations.gt);
    updateBoxLabels(predLabels, predBoxes, annotations.pred);
    const gtVertices = boxLines(gtBoxes), predVertices = boxLines(predBoxes);
    uploadLayer(pointsLayer, points);
    uploadLayer(gtLayer, gtVertices);
    uploadLayer(predLayer, predVertices);
    if (!trackingControl.hidden) uploadLayer(tracksLayer, trackLines(annotations.tracks));
    if (!fitted) {
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (const data of [points, gtVertices, predVertices]) {
        for (let i = 0; i < data.length; i += 3) {
          if (!Number.isFinite(data[i]) || !Number.isFinite(data[i + 1]) || !Number.isFinite(data[i + 2])) continue;
          for (let k = 0; k < 3; k++) {
            min[k] = Math.min(min[k], data[i + k]);
            max[k] = Math.max(max[k], data[i + k]);
          }
        }
      }
      if (Number.isFinite(min[0])) {
        center = min.map((v, i) => (v + max[i]) / 2);
        span = Math.max(1, Math.hypot(...max.map((v, i) => v - min[i])) * 0.56);
        target = center.slice();
        halfSpan = span;
        fitted = true;
      }
    }
    draw();
  }

  let drag = null;
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    if (drag || (event.button !== 0 && event.button !== 2)) return;
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, pan: event.button === 2};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (drag?.id !== event.pointerId) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (drag.pan || event.shiftKey) {
      const {right, up} = axes();
      const unit = 2 * halfSpan / Math.max(1, Math.min(canvas.clientWidth, canvas.clientHeight));
      target = target.map((v, i) => v + unit * (-dx * right[i] + dy * up[i]));
    } else {
      yaw -= dx * 0.006;
      pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch + dy * 0.006));
    }
    draw();
  });
  canvas.addEventListener("lostpointercapture", (event) => {
    if (drag?.id === event.pointerId) drag = null;
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    halfSpan = Math.max(0.05, Math.min(span * 20, halfSpan * Math.exp(event.deltaY * 0.001)));
    draw();
  }, {passive: false});
  document.querySelector("#top").addEventListener("click", () => resetView(true));
  document.querySelector("#reset").addEventListener("click", () => resetView());
  new ResizeObserver(draw).observe(canvas);

  let etag = null, selection = 0, lastStatus = "";
  let pollTimer, frameRequest;
  let reconstructionEnabled = false;
  let displayedFrame = null;
  let mapRequest = null;
  let mapFrame = null;

  function resetMap() {
    mapRequest?.abort();
    mapRequest = null;
    mapFrame = null;
    if (laneEnabled) uploadLaneLayers(null);
  }

  async function fetchMap(redraw = true) {
    if (!showMap() || displayedFrame === null || mapFrame === displayedFrame || mapRequest) return;
    const frame = displayedFrame;
    const request = new AbortController();
    mapRequest = request;
    try {
      const query = new URLSearchParams({channel: channel.value, frame_id: frame});
      const result = await fetch(`/api/map?${query}`, {
        cache: "no-store", signal: AbortSignal.any([request.signal, AbortSignal.timeout(2000)]),
      });
      const map = result.ok && result.status !== 204 ? await result.json() : null;
      if (mapRequest !== request || displayedFrame !== frame) return;
      if (String(map?.frame_id) === frame && Array.isArray(map.lanes)) {
        uploadLaneLayers(map);
        mapFrame = frame;
        if (redraw) draw();
      }
    } catch (error) {
      // A failed map fetch can be retried on the next point cloud poll.
    } finally {
      if (mapRequest === request) mapRequest = null;
    }
  }

  for (const {toggle} of laneLayers) toggle.addEventListener("change", fetchMap);

  function invalidateFrameRequest() {
    selection++;
    etag = null;
    clearTimeout(pollTimer);
    frameRequest?.abort();
    meshLayer.count = 0;
    displayedFrame = null;
    resetMap();
  }

  channel.addEventListener("change", () => {
    invalidateFrameRequest();
    for (const layer of layers) layer.count = 0;
    for (const group of boxLabelGroups) updateBoxLabels(group, noBoxes, []);
    fitted = false;
    status.textContent = `Waiting for ${channel.value}…`;
    draw();
    poll();
  });

  showReconstruction.addEventListener("change", () => {
    if (!reconstructionEnabled) return;
    invalidateFrameRequest();
    status.textContent = showReconstruction.checked ? "Waiting for reconstruction…" : "Waiting for live frame…";
    draw();
    poll();
  });

  async function poll() {
    if (applyingConfidence) return;
    const selected = selection;
    const request = new AbortController();
    frameRequest = request;
    const reconstruct = reconstructionEnabled && showReconstruction.checked;
    try {
      const query = new URLSearchParams({channel: channel.value});
      if (reconstruct) query.set("reconstruction", "1");
      const headers = etag ? {"If-None-Match": etag} : {};
      const response = await fetch(`/api/frame?${query}`, {headers, cache: "no-store", signal: request.signal});
      if (selected !== selection) return;
      syncConfidence(response);
      if (response.status === 204) {
        etag = null;
        meshLayer.count = 0;
        clearPredictionLayers();
        draw();
        status.textContent = reconstruct ? "Waiting for reconstruction…" : `Waiting for ${channel.value}…`;
        return;
      }
      if (response.status === 304) {
        fetchMap();
        status.textContent = lastStatus;
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.arrayBuffer();
      if (selected !== selection) return;
      const [count, gtCount, predCount] = ["X-Point-Count", "X-GT-Count", "X-Pred-Count"].map(
        (name) => Number.parseInt(response.headers.get(name), 10),
      );
      const reconHeader = (name) => {
        const value = response.headers.get(name);
        return value === null ? (reconstructionEnabled ? NaN : 0) : Number(value);
      };
      const meshCount = reconHeader("X-Recon-Count");
      const vertexCount = reconHeader("X-Recon-Vertices");
      const snapshot = reconstruct && response.headers.get("X-Recon-Snapshot") === "1";
      const gtOffset = count * 3;
      const predOffset = gtOffset + gtCount * 7;
      const meshOffset = predOffset + predCount * 7;
      const endOffset = meshOffset + vertexCount * 3;
      if (![count, gtCount, predCount, meshCount, vertexCount].every((n) => Number.isSafeInteger(n) && n >= 0) ||
          vertexCount % 3 !== 0 || data.byteLength <= endOffset * 4) {
        throw new Error("Invalid point cloud frame");
      }
      const floats = new Float32Array(data, 0, endOffset);
      const annotations = JSON.parse(annotationDecoder.decode(new Uint8Array(data, endOffset * 4)));
      if (annotations.gt?.length !== gtCount || annotations.pred?.length !== predCount) {
        throw new Error("Invalid box annotations");
      }
      const frame = response.headers.get("X-Frame-Id");
      if (frame !== displayedFrame) {
        resetMap();
        displayedFrame = frame;
      }
      await fetchMap(false);
      if (selected !== selection) return;
      updateFrame(floats.subarray(0, gtOffset), floats.subarray(gtOffset, predOffset),
        floats.subarray(predOffset, meshOffset), annotations, floats.subarray(meshOffset, snapshot ? endOffset : meshOffset));
      etag = response.headers.get("ETag");
      const sourcePoints = Number(response.headers.get("X-Source-Points"));
      const total = count < sourcePoints ? ` / ${sourcePoints.toLocaleString()}` : "";
      lastStatus = `${channel.value} · Frame ${frame} · ${count.toLocaleString()}${total} points · ${gtCount} GT · ${predCount} predicted`;
      if (reconstruct) lastStatus += snapshot ? ` · ${meshCount} vehicle meshes · Snapshot` : " · Waiting for reconstruction…";
      status.textContent = lastStatus;
    } catch (error) {
      if (selected !== selection) return;
      if (meshLayer.count) {
        meshLayer.count = 0;
        etag = null;
        draw();
      }
      status.textContent = `Preview unavailable (${error.message}); retrying…`;
    } finally {
      if (selected === selection) {
        frameRequest = null;
        pollTimer = setTimeout(poll, 100);
      }
    }
  }

  for (const name of channels) channel.add(new Option(name, name));
  document.querySelector("#channel-control").hidden = channels.length < 2;
  reconstructionEnabled = response.headers.get("X-Recon-Enabled") === "1";
  reconstructionControl.hidden = !reconstructionEnabled;
  showReconstruction.checked = reconstructionEnabled;
  trackingControl.hidden = response.headers.get("X-Tracking-Enabled") !== "1";
  for (const control of [laneNearbyControl, laneRoadControl, laneCurrentControl]) control.hidden = !laneEnabled;
  updateLaneStatus();
  syncConfidence(response);
  poll();
}

async function connect() {
  let response, channels;
  try {
    response = await fetch("/api/channels", {cache: "no-store"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    channels = await response.json();
  } catch (error) {
    status.textContent = `Could not load preview channels (${error.message}); retrying…`;
    setTimeout(connect, 1000);
    return;
  }
  if (!channels.length) {
    document.body.classList.add("camera-only");
    status.textContent = "LiDAR not enabled.";
    return;
  }
  try {
    run(channels, response);
  } catch (error) {
    status.textContent = error.message;
  }
}

connect();
