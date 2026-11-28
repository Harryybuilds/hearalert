/*
 * hearalert.js — HearAlert application logic
 * ---------------------------------------------------------------------------
 * Pipeline (matches Figure 1 of the Assessment 2 proposal):
 *
 *   microphone ──► 16 kHz mono stream ──► 1 s sliding window (0.5 s hop)
 *        ──► Edge Impulse impulse (Audio MFE + CNN, WebAssembly, on device)
 *        ──► class scores ──► threshold + consecutive-window check + cooldown
 *        ──► ALERT: screen flash + vibration + label
 *
 * Everything runs locally in the browser. Audio samples only ever exist in
 * memory inside a 1-second ring buffer; they are never stored or transmitted.
 *
 * The code also records evidence for the evaluation (Assessment 3):
 *   - DSP + inference time for every window (latency budget ≤ 50 ms)
 *   - every alert raised (false alarms per hour on background audio)
 *   - "sound onset → alert" delay tests (target ≤ 2 s)
 * and exports them as CSV.
 * ---------------------------------------------------------------------------
 */

/* global EdgeImpulseClassifier */
'use strict';

// ---------------------------------------------------------------------------
// 1. Configuration (defaults come from the Assessment 2 task definition)
// ---------------------------------------------------------------------------
const CONFIG = {
  threshold: 0.80,        // min confidence for an alert class to trigger
  cooldownMs: 10000,      // ignore new alerts for 10 s after an alert
  consecutive: 1,         // windows in a row above threshold before alerting
  hopMs: 500,             // re-classify every 0.5 s (window overlap 50 %)
  onsetTimeoutMs: 10000,  // onset test counts as MISSED after 10 s
  vibratePattern: [400, 150, 400, 150, 400],
  // Labels matching this pattern never raise alerts (background / unknown).
  nonAlertPattern: /background|noise|unknown|ambient|silence|other/i,
  maxLoggedWindows: 50000 // ~7 hours of windows at 2 per second
};

// ---------------------------------------------------------------------------
// 2. State
// ---------------------------------------------------------------------------
const state = {
  classifier: null,
  props: null,           // impulse properties from the WebAssembly export
  labels: [],
  alertLabels: new Set(),
  sampleRate: 16000,     // model input rate (read from the export)
  windowLen: 16000,      // samples per window (read from the export)
  ring: null,            // Float32Array ring buffer holding the last window
  ringPos: 0,
  samplesSeen: 0,
  samplesSinceRun: 0,
  hopSamples: 8000,
  resampler: null,
  audioCtx: null,
  stream: null,
  wakeLock: null,
  listening: false,
  startTime: 0,
  lastAlertTime: -Infinity,
  streak: {},            // consecutive-window counters per label
  latencies: [],
  windowsLog: [],
  alertsLog: [],
  testsLog: [],
  pendingMark: null      // active onset test, if any
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// 3. Model loading
// ---------------------------------------------------------------------------
async function loadModel() {
  try {
    state.classifier = new EdgeImpulseClassifier();
    await state.classifier.init();
    state.props = state.classifier.getProperties();

    state.sampleRate = Number(state.props.frequency) || 16000;
    state.windowLen = Number(state.props.input_features_count) || state.sampleRate;
    state.hopSamples = Math.round(state.sampleRate * CONFIG.hopMs / 1000);
    state.ring = new Float32Array(state.windowLen);

    // Discover labels by classifying one window of silence.
    const probe = state.classifier.classify(new Float32Array(state.windowLen));
    state.labels = probe.results.map((r) => r.label);
    state.labels.forEach((l) => {
      state.streak[l] = 0;
      if (!CONFIG.nonAlertPattern.test(l)) state.alertLabels.add(l);
    });

    buildBars();
    buildAlertClassBoxes();
    $('modelInfo').textContent =
      `Model: ${state.labels.length} classes · ${state.sampleRate} Hz · ` +
      `${(state.windowLen / state.sampleRate).toFixed(2)} s window · ` +
      `${CONFIG.hopMs} ms hop`;
    if (window.isSecureContext) {
      $('substatus').textContent = 'Model loaded. Tap Start to begin.';
    }
    $('startBtn').disabled = false;
  } catch (err) {
    console.error(err);
    $('substatus').innerHTML = `<span class="warn">Could not load model: ${escapeHtml(err.message)}</span>`;
  }
}

// ---------------------------------------------------------------------------
// 4. Microphone capture
// ---------------------------------------------------------------------------
// AudioWorklet that forwards raw microphone samples to the main thread in
// chunks of 2048 (the browser delivers 128 at a time).
const WORKLET_SRC = `
class Tap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.buf[this.n++] = ch[i];
        if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor('hearalert-tap', Tap);
`;

async function startListening() {
  $('startBtn').disabled = true;
  try {
    // Turn OFF the phone's speech processing: noise suppression and echo
    // cancellation are tuned for voice calls and can erase alarm beeps.
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false
      }
    });

    // Ask the browser to run the audio graph at the model's sample rate.
    // If it refuses, fall back to the device rate and resample in JS.
    try {
      state.audioCtx = new AudioContext({ sampleRate: state.sampleRate });
    } catch (e) {
      state.audioCtx = new AudioContext();
    }
    if (state.audioCtx.sampleRate !== state.sampleRate) {
      state.resampler = makeResampler(state.audioCtx.sampleRate, state.sampleRate);
    }

    const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'application/javascript' }));
    await state.audioCtx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);

    const source = state.audioCtx.createMediaStreamSource(state.stream);
    const tap = new AudioWorkletNode(state.audioCtx, 'hearalert-tap');
    const mute = state.audioCtx.createGain();
    mute.gain.value = 0; // keep the graph running without playing the mic back
    source.connect(tap).connect(mute).connect(state.audioCtx.destination);
    tap.port.onmessage = (ev) => onAudio(ev.data);

    await requestWakeLock();

    state.listening = true;
    state.startTime = performance.now();
    $('status').textContent = 'Listening…';
    $('substatus').textContent =
      `Mic at ${state.audioCtx.sampleRate} Hz` +
      (state.resampler ? ` → resampled to ${state.sampleRate} Hz` : '') +
      '. Keep this screen open.';
    $('startBtn').textContent = 'Stop listening';
    $('startBtn').disabled = false;
    $('startBtn').onclick = stopListening;
    $('markBtn').disabled = false;
    setInterval(updateStats, 1000);
  } catch (err) {
    console.error(err);
    $('substatus').innerHTML = `<span class="warn">Microphone error: ${escapeHtml(err.message)}</span>`;
    $('startBtn').disabled = false;
  }
}

function stopListening() {
  state.listening = false;
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  if (state.audioCtx) state.audioCtx.close();
  if (state.wakeLock) state.wakeLock.release().catch(() => {});
  $('status').textContent = 'Stopped';
  $('substatus').textContent = 'Tap Start to listen again (reload to reset the logs).';
  $('startBtn').textContent = 'Start listening';
  $('startBtn').onclick = () => location.reload();
  $('markBtn').disabled = true;
}

/** Linear-interpolation resampler that keeps its position between chunks. */
function makeResampler(fromRate, toRate) {
  const step = fromRate / toRate;
  let pos = 0;          // fractional read position into the current chunk
  let prev = 0;         // last sample of the previous chunk
  return (input) => {
    const out = [];
    while (pos < input.length) {
      const i = Math.floor(pos);
      const frac = pos - i;
      const a = i === 0 ? prev : input[i - 1];
      const b = input[i];
      // pos is offset by one so interpolation can span chunk boundaries
      out.push(a + (b - a) * frac);
      pos += step;
    }
    pos -= input.length;
    prev = input[input.length - 1];
    return Float32Array.from(out);
  };
}

/** Receive a chunk of microphone samples (floats in −1…1). */
function onAudio(chunk) {
  if (!state.listening) return;
  const samples = state.resampler ? state.resampler(chunk) : chunk;

  for (let i = 0; i < samples.length; i++) {
    // Edge Impulse audio models expect int16-range PCM values.
    const s = Math.max(-1, Math.min(1, samples[i]));
    state.ring[state.ringPos] = Math.round(s * 32767);
    state.ringPos = (state.ringPos + 1) % state.windowLen;
    state.samplesSeen++;
    state.samplesSinceRun++;

    // Classify every hop once a full window has been captured.
    if (state.samplesSeen >= state.windowLen && state.samplesSinceRun >= state.hopSamples) {
      state.samplesSinceRun = 0;
      runWindow();
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Classification + alert decision
// ---------------------------------------------------------------------------
const windowBuf = { data: null };

function runWindow() {
  // Unroll the ring buffer so the oldest sample is first.
  if (!windowBuf.data) windowBuf.data = new Float32Array(state.windowLen);
  const w = windowBuf.data;
  const head = state.ringPos;
  w.set(state.ring.subarray(head));
  w.set(state.ring.subarray(0, head), state.windowLen - head);

  const t0 = performance.now();
  let res;
  try {
    res = state.classifier.classify(w);
  } catch (err) {
    console.error(err);
    return;
  }
  const latency = performance.now() - t0; // DSP (MFE) + inference, on device
  state.latencies.push(latency);

  const scores = {};
  let top = { label: '', value: -1 };
  res.results.forEach((r) => {
    scores[r.label] = r.value;
    if (r.value > top.value) top = r;
  });

  const now = performance.now();
  const fired = decideAlert(scores, now);

  if (state.windowsLog.length < CONFIG.maxLoggedWindows) {
    state.windowsLog.push({
      t: ((now - state.startTime) / 1000).toFixed(2),
      iso: new Date().toISOString(),
      latency_ms: latency.toFixed(2),
      top: top.label,
      top_score: top.value.toFixed(4),
      alert: fired || '',
      scores
    });
  }
  updateBars(scores);
}

/**
 * Alert rule from the proposal:
 *   score ≥ threshold for `consecutive` windows in a row
 *   AND at least `cooldownMs` since the previous alert.
 * Returns the label that fired, or null.
 */
function decideAlert(scores, now) {
  let best = null;
  state.alertLabels.forEach((label) => {
    if ((scores[label] || 0) >= CONFIG.threshold) {
      state.streak[label]++;
    } else {
      state.streak[label] = 0;
    }
    if (state.streak[label] >= CONFIG.consecutive &&
        (!best || scores[label] > scores[best])) {
      best = label;
    }
  });
  // Non-alert labels never accumulate a streak.
  state.labels.forEach((l) => { if (!state.alertLabels.has(l)) state.streak[l] = 0; });

  if (best && now - state.lastAlertTime >= CONFIG.cooldownMs) {
    state.lastAlertTime = now;
    raiseAlert(best, scores[best], now);
    return best;
  }
  return null;
}

function raiseAlert(label, score, now) {
  const pretty = prettyLabel(label);

  // Visual alert: flashing screen + large label
  $('alertLabel').textContent = pretty;
  $('alertMeta').textContent =
    `Confidence ${(score * 100).toFixed(0)} % · ${new Date().toLocaleTimeString()}`;
  $('alert').classList.add('show');
  document.body.classList.remove('flash');
  void document.body.offsetWidth; // restart the CSS animation
  document.body.classList.add('flash');
  window.scrollTo({ top: 0, behavior: 'smooth' });

  // Haptic alert (Android Chrome; silently ignored where unsupported)
  if (navigator.vibrate) navigator.vibrate(CONFIG.vibratePattern);

  state.alertsLog.push({
    t: ((now - state.startTime) / 1000).toFixed(2),
    iso: new Date().toISOString(),
    label,
    score: score.toFixed(4),
    onset_test: state.pendingMark ? 'yes' : 'no'
  });
  const row = $('alertTable').tBodies[0].insertRow(0);
  row.innerHTML = `<td>${new Date().toLocaleTimeString()}</td><td>${escapeHtml(pretty)}</td>` +
                  `<td>${(score * 100).toFixed(0)} %</td>`;

  // Close an open onset test
  if (state.pendingMark) {
    finishOnsetTest('DETECTED: ' + pretty, (now - state.pendingMark.t) / 1000);
  }
}

// ---------------------------------------------------------------------------
// 6. Onset → alert tests
// ---------------------------------------------------------------------------
function markSoundStart() {
  if (state.pendingMark) return;
  const note = $('testNote').value.trim() || '(no note)';
  const t = performance.now();
  state.pendingMark = {
    t,
    note,
    timer: setTimeout(() => finishOnsetTest('MISSED', null), CONFIG.onsetTimeoutMs)
  };
  // Allow an immediate alert for the test even if the cooldown is active.
  state.lastAlertTime = -Infinity;
  $('markState').textContent = 'Waiting for alert…';
  $('markBtn').disabled = true;
}

function finishOnsetTest(result, delaySec) {
  const m = state.pendingMark;
  if (!m) return;
  clearTimeout(m.timer);
  state.pendingMark = null;
  const entry = {
    n: state.testsLog.length + 1,
    iso: new Date().toISOString(),
    note: m.note,
    result,
    delay_s: delaySec == null ? '' : delaySec.toFixed(2)
  };
  state.testsLog.push(entry);
  const row = $('testTable').tBodies[0].insertRow(0);
  row.innerHTML = `<td>${entry.n}</td><td>${escapeHtml(entry.note)}</td>` +
                  `<td>${escapeHtml(result)}</td><td>${entry.delay_s}</td>`;
  $('markState').textContent = result === 'MISSED' ? 'Missed (no alert in 10 s)' :
                               `Alert after ${entry.delay_s} s`;
  $('markBtn').disabled = !state.listening;
}

// ---------------------------------------------------------------------------
// 7. UI helpers
// ---------------------------------------------------------------------------
function prettyLabel(l) {
  return l.replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function buildBars() {
  const box = $('bars');
  box.innerHTML = '';
  state.labels.forEach((l) => {
    const d = document.createElement('div');
    d.className = 'bar' + (state.alertLabels.has(l) ? ' alertclass' : '');
    d.dataset.label = l;
    d.innerHTML =
      `<div class="lbl"><span>${escapeHtml(prettyLabel(l))}</span><span class="v">0.00</span></div>` +
      `<div class="track"><div class="fill"></div>` +
      (state.alertLabels.has(l) ? `<div class="thr" style="left:${CONFIG.threshold * 100}%"></div>` : '') +
      `</div>`;
    box.appendChild(d);
  });
}

function updateBars(scores) {
  document.querySelectorAll('#bars .bar').forEach((d) => {
    const v = scores[d.dataset.label] || 0;
    d.querySelector('.fill').style.width = (v * 100).toFixed(1) + '%';
    d.querySelector('.v').textContent = v.toFixed(2);
  });
}

function buildAlertClassBoxes() {
  const box = $('alertClassBoxes');
  box.innerHTML = '<p class="field" style="margin-bottom:4px">Classes that raise alerts:</p>';
  state.labels.forEach((l) => {
    const id = 'cls_' + l.replace(/\W/g, '_');
    const lab = document.createElement('label');
    lab.style.display = 'block';
    lab.innerHTML = `<input type="checkbox" id="${id}" ${state.alertLabels.has(l) ? 'checked' : ''}> ` +
                    escapeHtml(prettyLabel(l));
    lab.querySelector('input').onchange = (e) => {
      if (e.target.checked) state.alertLabels.add(l); else state.alertLabels.delete(l);
      state.streak[l] = 0;
      buildBars();
    };
    box.appendChild(lab);
  });
}

function percentile(arr, p) {
  if (!arr.length) return NaN;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}

function updateStats() {
  const lat = state.latencies;
  const avg = lat.reduce((a, b) => a + b, 0) / (lat.length || 1);
  $('sLatAvg').textContent = lat.length ? avg.toFixed(1) : '–';
  $('sLatP95').textContent = lat.length ? percentile(lat, 0.95).toFixed(1) : '–';
  $('sWindows').textContent = lat.length;
  $('sAlerts').textContent = state.alertsLog.length;
  const secs = state.listening ? (performance.now() - state.startTime) / 1000 : 0;
  if (state.listening) {
    $('sRuntime').textContent =
      `${Math.floor(secs / 3600) ? Math.floor(secs / 3600) + ':' : ''}` +
      `${String(Math.floor(secs / 60) % 60).padStart(secs >= 3600 ? 2 : 1, '0')}:` +
      `${String(Math.floor(secs % 60)).padStart(2, '0')}`;
    $('sRate').textContent = secs > 60 ? (state.alertsLog.length / (secs / 3600)).toFixed(1) : '–';
  }
}

function bindSettings() {
  const thr = $('thr'), cool = $('cool'), cons = $('cons');
  thr.value = CONFIG.threshold;
  cool.value = CONFIG.cooldownMs / 1000;
  cons.value = CONFIG.consecutive;
  const sync = () => {
    CONFIG.threshold = Number(thr.value);
    CONFIG.cooldownMs = Number(cool.value) * 1000;
    CONFIG.consecutive = Number(cons.value);
    $('thrVal').textContent = CONFIG.threshold.toFixed(2);
    $('coolVal').textContent = cool.value;
    $('consVal').textContent = cons.value;
    document.querySelectorAll('#bars .thr').forEach((t) => { t.style.left = CONFIG.threshold * 100 + '%'; });
  };
  [thr, cool, cons].forEach((el) => el.addEventListener('input', sync));
  sync();
}

// ---------------------------------------------------------------------------
// 8. Keep the screen awake (browsers stop the mic when a tab is hidden)
// ---------------------------------------------------------------------------
async function requestWakeLock() {
  try {
    if ('wakeLock' in navigator) state.wakeLock = await navigator.wakeLock.request('screen');
  } catch (e) {
    console.warn('Wake lock unavailable:', e.message);
  }
}

document.addEventListener('visibilitychange', () => {
  if (!state.listening) return;
  if (document.visibilityState === 'visible') {
    requestWakeLock();
    if (state.audioCtx && state.audioCtx.state === 'suspended') state.audioCtx.resume();
  } else {
    // Logged so the "app hidden" limitation can be evidenced in the evaluation.
    state.alertsLog.push({
      t: ((performance.now() - state.startTime) / 1000).toFixed(2),
      iso: new Date().toISOString(),
      label: '(app hidden — listening may pause)',
      score: '',
      onset_test: ''
    });
  }
});

// ---------------------------------------------------------------------------
// 9. CSV export
// ---------------------------------------------------------------------------
function toCsv(rows, cols) {
  const esc = (v) => {
    const s = v == null ? '' : String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
}

function download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function stamp() {
  return new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
}

function bindExports() {
  $('dlWindows').onclick = () => {
    const rows = state.windowsLog.map((w) => {
      const r = { t: w.t, iso: w.iso, latency_ms: w.latency_ms, top: w.top,
                  top_score: w.top_score, alert: w.alert };
      state.labels.forEach((l) => { r['p_' + l] = (w.scores[l] || 0).toFixed(4); });
      return r;
    });
    const cols = ['t', 'iso', 'latency_ms', 'top', 'top_score', 'alert',
                  ...state.labels.map((l) => 'p_' + l)];
    download(`hearalert-windows-${stamp()}.csv`, toCsv(rows, cols));
  };
  $('dlAlerts').onclick = () =>
    download(`hearalert-alerts-${stamp()}.csv`,
      toCsv(state.alertsLog, ['t', 'iso', 'label', 'score', 'onset_test']));
  $('dlTests').onclick = () =>
    download(`hearalert-onset-tests-${stamp()}.csv`,
      toCsv(state.testsLog, ['n', 'iso', 'note', 'result', 'delay_s']));
}

// ---------------------------------------------------------------------------
// 10. Start-up
// ---------------------------------------------------------------------------
window.addEventListener('DOMContentLoaded', () => {
  bindSettings();
  bindExports();
  $('startBtn').onclick = startListening;
  $('markBtn').onclick = markSoundStart;
  if (!window.isSecureContext) {
    $('substatus').innerHTML =
      '<span class="warn">This page must be opened over HTTPS (or localhost) for microphone access.</span>';
  }
  loadModel();
});
