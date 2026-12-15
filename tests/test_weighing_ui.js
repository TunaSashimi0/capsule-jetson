/* Run with Node; exercises the lightweight UI without a browser dependency. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

(async () => {
  const elements = new Map(), events = {}, timers = new Map(), requests = [];
  let timerId = 0, now = 100000, draws = 0, maxSegments = 0, segments = 0;
  const context = {
    setTransform() {}, clearRect() { segments = 0; draws++; }, fillText() {},
    beginPath() {}, moveTo(x, y) { assert.ok(Number.isFinite(x + y)); },
    lineTo(x, y) { assert.ok(Number.isFinite(x + y)); segments++; maxSegments = Math.max(maxSegments, segments); },
    stroke() {}, arc() {}, fill() {}
  };
  const element = (id) => {
    if (id === "scale-demo-load") return null;
    if (!elements.has(id)) elements.set(id, {
      textContent: "", open: id === "scale-history", clientWidth: 600, width: 0, height: 0,
      disabled: false, listeners: {}, getContext: () => context,
      addEventListener(name, callback) { this.listeners[name] = callback; }
    });
    return elements.get(id);
  };
  let scale = {
    enabled: true, calibrated: true, tared: true, stable: true, fresh: true,
    weight_grams: 12.345, reference_grams: 5, sample_time: 1, tare_generation: 1,
    manual_controls_available: true, raw_counts: 112345,
    last_record: {total_weight_grams: 12.345, average_capsule_weight_grams: 1.2345, capsule_count: 10}
  };
  const document = {hidden: false, getElementById: element, addEventListener: (name, callback) => { events[name] = callback; }};
  const sandbox = {
    document, window: {devicePixelRatio: 1, addEventListener() {}}, Date: {now: () => now},
    setTimeout(callback, delay) { const id = ++timerId; timers.set(id, {callback, delay}); return id; },
    clearTimeout(id) { timers.delete(id); },
    async fetch(url, options = {}) {
      requests.push({url, options});
      return {ok: true, json: async () => url.endsWith("check-reference")
        ? {result: {expected_grams: 5, measured_grams: 5.01, difference_grams: 0.01}}
        : {...scale}};
    }
  };
  const settle = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../src/app/static/weighing.js"), "utf8"), sandbox);
  await settle();
  assert.equal(element("scale-weight").textContent, "12.35");
  assert.equal(element("scale-average").textContent, "1.23");
  assert.equal(element("scale-setup").open, false, "saved calibration should not reopen setup");
  assert.match(element("scale-calibration-state").textContent, /Saved calibration in use/);
  for (let i = 0; i < 80; i++) {
    assert.equal(timers.size, 1);
    const [id, timer] = timers.entries().next().value;
    timers.delete(id);
    assert.equal(timer.delay, 1000);
    now += 1000; scale.sample_time++;
    await timer.callback(); await settle();
  }
  assert.ok(draws > 70 && maxSegments <= 64, "chart work must stay bounded to the recent minute");
  assert.ok(requests.every(({url}) => url === "/weighing/stats"), "chart must not request inference snapshots");
  document.hidden = true; events.visibilitychange(); await settle();
  assert.equal(timers.size, 0, "background tabs must stop polling");
  document.hidden = false; events.visibilitychange(); await settle();
  element("scale-reference").listeners.click(); await settle();
  assert.match(element("scale-message").textContent, /difference 0.01 g.*Saved calibration retained/);
  assert.ok(requests.some(({url}) => url === "/weighing/check-reference"));
  assert.ok(!requests.some(({url}) => url === "/weighing/calibrate"));
  console.log("Weighing UI passed: two decimal grams, persistent calibration workflow, bounded chart, 1 Hz lightweight polling, hidden-tab pause and reference check.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
