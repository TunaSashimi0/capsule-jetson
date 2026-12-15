/* One small weight request per second; history and drawing stay in the browser. */
(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const canvas = byId("scale-chart");
  const historyDetails = byId("scale-history");
  const history = [];
  const maxPoints = 61;
  const windowMs = 60000;
  const buttons = ["scale-tare", "scale-calibrate", "scale-record", "scale-reference", "scale-demo-load"];
  let timer, inFlight = false, busy = false, state = {}, initial = true;
  let lastSample = null, tareGeneration = null;

  function grams(value) {
    if (value == null || !Number.isFinite(Number(value))) return "—";
    const rounded = Number(value).toFixed(2);
    return rounded === "-0.00" ? "0.00" : rounded;
  }

  function drawHistory() {
    if (document.hidden || !historyDetails.open) return;
    const width = Math.round(canvas.clientWidth);
    if (!width) return;
    const height = 120, ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
      canvas.width = width * ratio;
      canvas.height = height * ratio;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const values = history.filter((point) => point.value != null).map((point) => point.value);
    if (!values.length) return;
    const lo = Math.min(...values), hi = Math.max(...values);
    const margin = Math.max(0.02, (hi - lo) * 0.15);
    const bottom = lo - margin, top = hi + margin;
    const left = 64, right = width - 12, chartTop = 12, chartBottom = height - 24;
    const y = (value) => chartBottom - (value - bottom) / (top - bottom) * (chartBottom - chartTop);
    const now = Date.now();
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#9da7b3";
    ctx.strokeStyle = "#303842";
    [top, (top + bottom) / 2, bottom].forEach((value) => {
      ctx.fillText(`${grams(value)} g`, 4, y(value) + 4);
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
    });
    ctx.fillText("−60 s", left, height - 5);
    ctx.fillText("Now", right - 24, height - 5);
    ctx.strokeStyle = "#55d88a";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let previous = null;
    history.forEach((point) => {
      if (point.value == null || now - point.time > windowMs) { previous = null; return; }
      const x = left + (1 - (now - point.time) / windowMs) * (right - left);
      if (previous != null && point.time - previous < 2500) ctx.lineTo(x, y(point.value));
      else ctx.moveTo(x, y(point.value));
      previous = point.time;
    });
    ctx.stroke();
    const latest = history[history.length - 1];
    if (latest && latest.value != null) {
      const x = left + (1 - (now - latest.time) / windowMs) * (right - left);
      ctx.beginPath(); ctx.arc(x, y(latest.value), 2.5, 0, Math.PI * 2); ctx.fillStyle = "#55d88a"; ctx.fill();
    }
  }

  function render(scale) {
    state = scale;
    byId("scale-weight").textContent = grams(scale.weight_grams);
    byId("scale-status").textContent = scale.error || (!scale.enabled ? "Disabled"
      : !scale.calibrated ? "Initial calibration needed"
      : !scale.tared ? "Calibration saved · zero empty chamber"
      : `${scale.stable ? "Stable" : "Settling"} · zeroed`);
    byId("scale-calibration-state").textContent = scale.calibrated
      ? `Saved calibration in use. Zero the empty chamber between passes.${scale.reference_grams != null ? ` Reference mass: ${grams(scale.reference_grams)} g.` : ""}`
      : "Complete initial calibration once, then only zero the empty chamber between passes.";
    if (initial) { byId("scale-setup").open = scale.enabled && !scale.calibrated; initial = false; }
    byId("scale-calibrate").textContent = scale.calibrated ? "Replace saved calibration" : "Save initial calibration";
    byId("scale-reference").textContent = scale.reference_grams != null
      ? `Check ${grams(scale.reference_grams)} g reference` : "Check saved reference";
    buttons.forEach((id) => {
      const button = byId(id);
      if (button) button.disabled = busy || !scale.enabled || !scale.manual_controls_available;
    });
    byId("scale-reference").disabled ||= !scale.calibrated || !scale.tared || scale.reference_grams == null;
    byId("scale-record").disabled ||= !scale.calibrated || !scale.tared;
    const saved = scale.last_record || {};
    byId("scale-total").textContent = grams(saved.total_weight_grams);
    byId("scale-count").textContent = saved.capsule_count ?? "—";
    byId("scale-average").textContent = grams(saved.average_capsule_weight_grams);
    byId("scale-detail").textContent = `Raw counts: ${scale.raw_counts == null ? "—" : Number(scale.raw_counts).toFixed(0)}${saved.timestamp ? ` · Last saved: ${saved.timestamp}` : ""}`;
    if (tareGeneration !== scale.tare_generation) { history.length = 0; lastSample = null; tareGeneration = scale.tare_generation; }
    const now = Date.now();
    if (scale.sample_time !== lastSample || !scale.fresh) {
      history.push({time: now, value: scale.fresh ? scale.weight_grams : null});
      lastSample = scale.sample_time;
    }
    while (history.length > maxPoints || (history.length && now - history[0].time > windowMs)) history.shift();
    byId("scale-chart-caption").textContent = scale.calibrated && scale.tared
      ? "Net grams · updates once per second · gaps indicate unavailable readings."
      : scale.calibrated ? "Zero the empty chamber to start the weight trace." : "Waiting for initial calibration.";
    drawHistory();
  }

  async function refresh() {
    if (inFlight || document.hidden) return;
    inFlight = true;
    try {
      const response = await fetch("/weighing/stats", {cache: "no-store"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      render(await response.json());
    } catch (error) {
      byId("scale-status").textContent = `Scale unavailable: ${error.message}`;
      byId("scale-weight").textContent = "—";
      history.push({time: Date.now(), value: null});
      while (history.length > maxPoints) history.shift();
      drawHistory();
    } finally { inFlight = false; }
  }

  function schedule() {
    clearTimeout(timer);
    if (!document.hidden) timer = setTimeout(async () => { await refresh(); schedule(); }, 1000);
  }

  async function action(name, payload) {
    if (busy) return;
    busy = true; render(state);
    byId("scale-message").textContent = "Waiting for settled scale samples…";
    try {
      const response = await fetch(`/weighing/${name}`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        ...(payload ? {body: JSON.stringify(payload)} : {})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
      if (name === "check-reference") {
        byId("scale-message").textContent = `Reference ${grams(data.result.expected_grams)} g · measured ${grams(data.result.measured_grams)} g · difference ${grams(data.result.difference_grams)} g. Saved calibration retained.`;
      } else {
        byId("scale-message").textContent = name === "calibrate"
          ? "Calibration saved for future passes. Remove the reference mass and zero the empty chamber."
          : name === "tare" ? "Empty chamber zeroed. Saved calibration retained."
          : name === "demo-load" ? "Simulated load updated." : "Weight, count and average saved.";
        if (name === "calibrate") byId("scale-setup").open = false;
      }
    } catch (error) { byId("scale-message").textContent = error.message; }
    finally { busy = false; await refresh(); }
  }

  byId("scale-tare").addEventListener("click", () => action("tare"));
  byId("scale-record").addEventListener("click", () => action("record"));
  byId("scale-reference").addEventListener("click", () => action("check-reference"));
  byId("scale-calibrate").addEventListener("click", () => {
    const known = Number(byId("scale-known-mass").value);
    if (!Number.isFinite(known) || known <= 0) { byId("scale-message").textContent = "Enter the measured reference mass in grams."; return; }
    action("calibrate", {known_grams: known});
  });
  byId("scale-demo-load")?.addEventListener("click", () => action("demo-load", {grams: Number(byId("scale-demo-mass").value)}));
  historyDetails.addEventListener("toggle", drawHistory);
  window.addEventListener("resize", drawHistory);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); schedule(); });
  refresh(); schedule();
})();
