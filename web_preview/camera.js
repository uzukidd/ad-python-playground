"use strict";

(() => {
  const control = document.querySelector("#camera-control");
  const toggle = document.querySelector("#show-camera");
  const panel = document.querySelector("#camera-panel");
  const image = document.querySelector("#camera-image");
  const status = document.querySelector("#camera-status");
  const cameraName = document.querySelector("#camera-name");
  const select = document.querySelector("#camera-select");
  const roadControl = document.querySelector("#road-plane-control");
  const roadToggle = document.querySelector("#show-road-plane");
  let roadCameraIndex = -1;
  let etag = null, imageUrl = null, timer, request;

  async function poll() {
    const controller = new AbortController();
    request = controller;
    try {
      const query = new URLSearchParams({name: select.value});
      const showRoad = !roadControl.hidden && roadToggle.checked;
      if (showRoad) query.set("road_plane", "1");
      const response = await fetch(`/api/camera/frame?${query}`, {
        cache: "no-store", headers: etag ? {"If-None-Match": etag} : {},
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
      });
      if (controller.signal.aborted) return;
      if (response.status === 204) {
        status.textContent = "Waiting for camera…";
      } else if (response.status === 304) {
        return;
      } else if (response.ok) {
        const jpeg = await response.blob();
        if (controller.signal.aborted) return;
        const oldUrl = imageUrl;
        imageUrl = URL.createObjectURL(jpeg);
        image.src = imageUrl;
        image.hidden = false;
        if (oldUrl) URL.revokeObjectURL(oldUrl);
        etag = response.headers.get("ETag");
        const roadState = showRoad && response.headers.get("X-Road-Plane") !== "1" ? " · No road plane" : "";
        status.textContent = `Frame ${response.headers.get("X-Frame-Id")}${roadState}`;
      } else {
        throw new Error(`HTTP ${response.status}`);
      }
    } catch (error) {
      if (!controller.signal.aborted) status.textContent = `Camera unavailable (${error.message})`;
    } finally {
      if (request === controller && !controller.signal.aborted) {
        request = null;
        timer = setTimeout(poll, 100);
      }
    }
  }

  function updateVisibility() {
    panel.hidden = !toggle.checked;
    roadControl.hidden = select.selectedIndex !== roadCameraIndex || roadCameraIndex < 0;
    clearTimeout(timer);
    request?.abort();
    image.hidden = true;
    image.removeAttribute("src");
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = null;
    if (toggle.checked) {
      etag = null;
      status.textContent = "Waiting for camera…";
      poll();
    }
  }

  async function connect() {
    try {
      const response = await fetch("/api/cameras", {cache: "no-store", signal: AbortSignal.timeout(5000)});
      if (!response.ok) return;
      const names = await response.json();
      if (!Array.isArray(names) || !names.length) return;
      roadCameraIndex = Number.parseInt(response.headers.get("X-Road-Plane-Camera"), 10);
      if (!Number.isInteger(roadCameraIndex)) roadCameraIndex = -1;
      for (const name of names) select.add(new Option(name, name));
      cameraName.textContent = names[0];
      cameraName.hidden = names.length > 1;
      select.hidden = names.length < 2;
      control.hidden = false;
      toggle.addEventListener("change", updateVisibility);
      select.addEventListener("change", updateVisibility);
      roadToggle.addEventListener("change", updateVisibility);
      updateVisibility();
    } catch (error) {
      setTimeout(connect, 1000);
    }
  }

  connect();
})();
