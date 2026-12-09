"use strict";

(() => {
  const value = document.querySelector("#speed-value");

  async function poll() {
    let delay = 200;
    try {
      const response = await fetch("/api/speed", {cache: "no-store", signal: AbortSignal.timeout(5000)});
      if (response.status === 204) {
        value.textContent = "—";
      } else if (response.ok) {
        const {speed_kmh} = await response.json();
        value.textContent = Number.isFinite(speed_kmh) ? Math.round(speed_kmh) : "—";
      } else {
        throw new Error(`HTTP ${response.status}`);
      }
    } catch {
      value.textContent = "—";
      delay = 1000;
    }
    setTimeout(poll, delay);
  }

  poll();
})();
