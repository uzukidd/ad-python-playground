"use strict";

(() => {
  const controls = document.querySelector("#recording-control");
  const start = document.querySelector("#recording-start");
  const stop = document.querySelector("#recording-stop");
  const status = document.querySelector("#recording-status");
  const output = document.querySelector("#recording-output");
  const error = document.querySelector("#recording-error");
  const labels = new Map([
    ["idle", "Idle"],
    ["recording", "Recording"],
    ["stopping", "Stopping…"],
    ["stopped", "Stopped"],
    ["completed", "Completed"],
    ["error", "Error"],
  ]);
  let current = null;
  let available = false;
  let pending = null;
  let requestError = "";
  let actionError = "";
  let timer;
  let statusRequest;

  function render() {
    controls.hidden = current === null;
    const busy = !available || pending !== null || !current || current.state === "stopping";
    start.disabled = busy || current.state === "recording";
    stop.disabled = busy || current.state !== "recording";
    if (!current) return;

    let state = labels.get(current.state);
    if (pending) state = pending === "start" ? "Starting…" : "Stopping…";
    const skipped = current.skippedNoPlane ? ` · ${current.skippedNoPlane.toLocaleString()} skipped (no road plane)` : "";
    const message = `${state} · ${current.saved.toLocaleString()} saved${skipped}`;
    if (status.textContent !== message) status.textContent = message;
    output.hidden = !current.output;
    if (output.title !== (current.output || "")) {
      output.title = current.output || "";
      output.textContent = current.output ? `Output: ${current.output}` : "";
    }
    const problem = requestError || current.error || actionError || "";
    if (error.textContent !== problem) error.textContent = problem;
    error.hidden = !problem;
  }

  async function readStatus(response) {
    const body = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(typeof body?.error === "string" && body.error ? body.error : `HTTP ${response.status}`);
    }
    if (!body || !labels.has(body.state) || !Number.isSafeInteger(body.saved) || body.saved < 0) {
      throw new Error("Invalid capture status");
    }
    return {
      state: body.state,
      saved: body.saved,
      skippedNoPlane: Number.isSafeInteger(body.skipped_no_plane) && body.skipped_no_plane > 0
        ? body.skipped_no_plane : 0,
      output: typeof body.output === "string" ? body.output : "",
      error: typeof body.error === "string" ? body.error : "",
    };
  }

  async function poll() {
    const controller = new AbortController();
    statusRequest = controller;
    try {
      const response = await fetch("/api/recording", {
        cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
      });
      const next = response.status === 404 ? null : await readStatus(response);
      if (statusRequest !== controller) return;
      current = next;
      available = next !== null;
      requestError = "";
      if (!available) actionError = "";
    } catch (error) {
      if (statusRequest !== controller) return;
      available = false;
      requestError = `Capture status unavailable (${error.message}); retrying…`;
    } finally {
      if (statusRequest === controller) {
        statusRequest = null;
        render();
        // A disabled recorder stays hidden; no need to poll an absent endpoint.
        if (current || requestError) timer = setTimeout(poll, 1000);
      }
    }
  }

  async function changeCapture(action) {
    if (pending || !available || (action === "start" ? start.disabled : stop.disabled)) return;
    pending = action;
    requestError = actionError = "";
    clearTimeout(timer);
    statusRequest?.abort();
    statusRequest = null;
    render();
    try {
      const response = await fetch(`/api/recording/${action}`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: "{}",
        signal: AbortSignal.timeout(5000),
      });
      current = await readStatus(response);
    } catch (error) {
      available = false;
      actionError = `Could not ${action} capture: ${error.message}`;
    } finally {
      pending = null;
      render();
      poll();
    }
  }

  start.addEventListener("click", () => changeCapture("start"));
  stop.addEventListener("click", () => changeCapture("stop"));
  poll();
})();
