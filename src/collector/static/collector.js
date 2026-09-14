const $ = id => document.getElementById(id);
let state = null, busy = false;
const imagingInitialized = [false, false];
document.querySelectorAll('.camera').forEach((article, i) => {
  article.querySelector('.viewport').insertAdjacentHTML('beforeend', `<div id="roi${i}" class="roi-box" hidden></div>`);
  article.insertAdjacentHTML('beforeend', `
    <p id="quality${i}" class="quality"></p>
    <div class="inspection-links"><a href="/api/inspection/${i}" target="_blank" rel="noopener">Full-resolution original ↗</a><a href="/api/inspection/${i}?processed=true" target="_blank" rel="noopener">Enhanced view ↗</a><a href="/api/inspection/${i}?roi=true" target="_blank" rel="noopener">Focus region ↗</a></div>
    <details class="imaging-panel" open><summary>Lighting, focus & surface detail</summary>
    <form id="imaging${i}" class="imaging-form">
      <label>Exposure (µs; 0 = auto)<input name="exposure_us" type="number" min="0" max="47000" step="100" required></label>
      <label>Analog gain (auto ceiling)<input name="analog_gain" type="number" min="1" max="8" step="0.1" required></label>
      <label>Digital gain<input name="digital_gain" type="number" min="1" max="4" step="0.1" required></label>
      <label>Focus position (blank = scan)<input name="focus_position" type="number" min="0" max="1023" step="1" placeholder="Autofocus"></label>
      <label>Focus region<select name="roi_size"><option value="0.25">25% · small capsule</option><option value="0.5">50% · central area</option><option value="1">Entire image</option></select></label>
      <label>Preview brightness (gamma)<input name="gamma" type="number" min="0.5" max="2.5" step="0.1" required></label>
      <label>Local contrast (CLAHE; 0 = off)<input name="clahe" type="number" min="0" max="4" step="0.1" required></label>
      <label>Temporal noise reduction<select name="tnr_mode"><option value="0">Off</option><option value="1">Fast</option><option value="2">High quality</option></select></label>
      <label>ISP edge enhancement<select name="ee_mode"><option value="0">Off</option><option value="1">Fast</option><option value="2">High quality</option></select></label>
      <input name="roi_x" type="hidden"><input name="roi_y" type="hidden">
      <label class="wide check"><input name="save_enhanced" type="checkbox"> Save enhanced JPEG copies alongside originals</label>
      <div class="wide imaging-actions"><button type="submit">Apply settings</button><button type="button" data-refocus="${i}">Apply & refocus region</button></div>
      <small class="wide">Gamma above 1 brightens the view. Originals retain sensor exposure and ISP settings. Longer exposure suits stationary capsules; noise reduction can smooth fine texture. Changes are saved on the Jetson.</small>
    </form></details>`);
  const form = $(`imaging${i}`);
  form.addEventListener('submit', event => {event.preventDefault(); applyImaging(i, false);});
  form.querySelector('[data-refocus]').addEventListener('click', () => applyImaging(i, true));
  form.elements.roi_size.addEventListener('change', () => {
    const size = Number(form.elements.roi_size.value);
    form.elements.roi_x.value = Math.min(Number(form.elements.roi_x.value), 1-size);
    form.elements.roi_y.value = Math.min(Number(form.elements.roi_y.value), 1-size);
    showRoi(i);
  });
  $(`preview${i}`).addEventListener('click', event => {
    if (busy || state?.batch || !imagingInitialized[i]) return;
    const rect = event.target.getBoundingClientRect(), size = Number(form.elements.roi_size.value);
    form.elements.roi_x.value = Math.max(0, Math.min(1-size, (event.clientX-rect.left)/rect.width-size/2)).toFixed(4);
    form.elements.roi_y.value = Math.max(0, Math.min(1-size, (event.clientY-rect.top)/rect.height-size/2)).toFixed(4);
    showRoi(i); message(`Camera ${i+1}: focus region moved. Use Apply & refocus region to focus on this area.`);
  });
});
function showRoi(i) {
  const form = $(`imaging${i}`), box = $(`roi${i}`);
  box.hidden = false;
  box.style.left = `${Number(form.elements.roi_x.value)*100}%`;
  box.style.top = `${Number(form.elements.roi_y.value)*100}%`;
  box.style.width = box.style.height = `${Number(form.elements.roi_size.value)*100}%`;
}
async function applyImaging(i, refocus) {
  const form = $(`imaging${i}`);
  if (busy || !form.reportValidity()) return;
  const payload = {};
  for (const [key, value] of new FormData(form)) payload[key] = Number(value);
  payload.focus_position = form.elements.focus_position.value === '' ? null : Number(form.elements.focus_position.value);
  payload.save_enhanced = form.elements.save_enhanced.checked;
  busy = true; controls();
  try {
    await request(`/api/camera/${i}/settings?refocus=${refocus}`, payload);
    if (refocus) form.elements.focus_position.value = '';
    message(`Camera ${i+1}: settings saved${refocus ? '; refocusing the selected region' : ''}. Wait for the live view to return.`);
    await poll();
  } catch (error) {message(error.message, true);}
  finally {busy = false; controls();}
}
try { $('session').value = localStorage.getItem('capture-session') || ''; } catch (_) {}
if (!$('session').value) $('session').value = `capsules-${new Date().toISOString().slice(0,10)}`;

function message(text, error = false) {
  $('message').textContent = text;
  $('message').classList.toggle('error', error);
}
function controls() {
  const active = !!state?.batch;
  const ready = state?.cameras.every(c => c.ready);
  $('capture').disabled = busy || active || !ready;
  $('start').disabled = busy || active || !ready;
  $('start').hidden = active;
  $('stop').hidden = !active;
  $('stop').disabled = busy;
  ['session', 'interval', 'limit'].forEach(id => $(id).disabled = busy || active);
  for (let i=0; i<2; i++) for (const input of $(`imaging${i}`).elements) input.disabled = busy || active || !state;
}
async function request(path, body) {
  const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body || {})});
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Check the session name, interval and pair count.');
  return result;
}
async function action(path) {
  if (busy) return;
  const session = $('session').value.trim();
  if (path !== 'batch/stop' && !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(session)) {
    message('Enter a session name using letters, numbers, hyphens or underscores.', true); return;
  }
  if (path === 'batch/start' && (!$('interval').reportValidity() || !$('limit').reportValidity())) return;
  busy = true; controls();
  try {
    try { localStorage.setItem('capture-session', session); } catch (_) {}
    const result = await request(`/api/${path}`, {session, ...(path === 'batch/start' ? {interval:Number($('interval').value), limit:Number($('limit').value)} : {})});
    if (path === 'capture') message(`Saved both images to ${result.session}/${result.id}`);
    else message(path === 'batch/start' ? 'Timed capture started. You can leave this page open or close the tab.' : 'Timed capture stopped. All completed pairs are saved.');
    await poll();
  } catch (error) { message(error.message, true); }
  finally { busy = false; controls(); }
}
async function poll() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('Status unavailable');
    const previous = state;
    state = await response.json();
    $('connection').textContent = state.cameras.every(c => c.ready) ? 'Both cameras live' : 'Waiting for cameras';
    $('connection').classList.toggle('live', state.cameras.every(c => c.ready));
    $('demo').hidden = !state.demo;
    state.cameras.forEach((camera, i) => {
      $(`source${i}`).textContent = camera.source;
      $(`camera${i}`).textContent = camera.ready ? `${camera.width} × ${camera.height} · Full-resolution capture${camera.focus_warning ? ' · Autofocus warning: ' + camera.focus_warning : ''}` : camera.status;
      if (!camera.ready) {$(`preview${i}`).hidden = true; $(`placeholder${i}`).hidden = false;}
      if (camera.imaging && !imagingInitialized[i]) {
        const form = $(`imaging${i}`);
        for (const [key,value] of Object.entries(camera.imaging)) {
          const input = form.elements.namedItem(key);
          if (input) {if (input.type === 'checkbox') input.checked = value; else input.value = value ?? '';}
        }
        imagingInitialized[i] = true; showRoi(i);
      }
      const m = camera.metrics, f = camera.focus;
      $(`quality${i}`).textContent = m ? `Region: brightness ${m.mean_luma}/255 · highlights ${m.highlight_pct}% · shadows ${m.shadow_pct}% · sharpness ${m.sharpness}${f ? ' · focus '+f.position+' / I²C '+f.bus : ''}` : '';
    });
    $('count').textContent = state.saved_images.toLocaleString();
    const batch = state.batch || state.last_batch;
    $('progress').textContent = batch ? `${batch.captured} / ${batch.limit || '∞'}${state.batch ? ' · running' : ' · stopped'}` : '—';
    $('space').textContent = `${state.free_gb} GB`;
    $('storage').textContent = state.host_storage || state.storage;
    // Quote any configured output path for use in a host shell.
    const remote = `tuna@JETSON_HOST:${state.host_storage || state.storage}/`;
    $('transfer').textContent = `rsync -av --progress --exclude='.pending-*' '${remote.replaceAll("'", "'\\''")}' ./training-captures/`;
    if (state.last_capture) $('last').textContent = `Last saved pair: ${state.last_capture.session}/${state.last_capture.id}`;
    if (state.error) message(`Capture stopped: ${state.error}`, true);
    else if (previous?.batch && !state.batch && state.last_batch?.limit && state.last_batch.captured >= state.last_batch.limit) message(`Completed ${state.last_batch.captured} pairs. Images are saved on the Jetson.`);
    else if (!previous?.cameras.every(c => c.ready) && state.cameras.every(c => c.ready)) message('Ready. Capture a pair or start timed collection.');
  } catch (_) {
    state = null;
    $('connection').textContent = 'Disconnected';
    $('connection').classList.remove('live');
    message('Cannot reach the collector. Check the service or SSH tunnel. Timed capture may still be running on the Jetson.', true);
  }
  controls();
}
async function preview(index) {
  try {
    if (state?.cameras[index].ready && !document.hidden) {
      const response = await fetch(`/api/preview/${index}`);
      if (response.status === 200) {
        const url = URL.createObjectURL(await response.blob());
        const img = $(`preview${index}`), old = img.dataset.url;
        img.src = url; img.dataset.url = url;
        img.hidden = false; $(`placeholder${index}`).hidden = true;
        if (old) URL.revokeObjectURL(old);
      }
    }
  } catch (_) {} finally { setTimeout(() => preview(index), 250); }
}
$('capture').addEventListener('click', () => action('capture'));
$('start').addEventListener('click', () => action('batch/start'));
$('stop').addEventListener('click', () => action('batch/stop'));
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !event.repeat && !['INPUT','BUTTON','TEXTAREA','SUMMARY'].includes(event.target.tagName)) {
    event.preventDefault(); if (!$('capture').disabled) action('capture');
  }
});
async function statusLoop() { await poll(); setTimeout(statusLoop, 1000); }
statusLoop(); preview(0); preview(1);
