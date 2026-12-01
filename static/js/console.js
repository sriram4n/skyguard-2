// The operator console. One page, two sources: /phone and /webcam differ only
// in which Source class is driving the stage and what the Source tab shows.

import { $, $$, api, alarm, blip, clamp, debounce, el, fmt, relativeTime, Socket, store, toast } from './util.js';
import { Overlay } from './overlay.js';
import { PhoneSource, WebcamSource } from './sources.js';

const MODE = location.pathname.replace(/\/+$/, '').endsWith('webcam') ? 'webcam' : 'phone';
// Printed at start-up so a stale cached console is obvious at a glance.
const BUILD = '2.0.2';

/**
 * Build the stage's media element - and only the one this mode needs.
 *
 * The page used to carry a <video> and an <img> together and hide whichever
 * was idle. An empty <img> still paints its opaque background, so on the
 * webcam page it sat on top of the live video and the picture was invisible.
 * Creating just one element removes the possibility entirely, without
 * depending on a stylesheet the browser may have cached.
 */
function buildMedia() {
  const stage = $('#stage');
  if (MODE === 'webcam') {
    const video = el('video', { id: 'cam', playsinline: true, autoplay: true, muted: true });
    video.muted = true;            // the attribute alone does not always take
    stage.prepend(video);
    return { video, feed: null };
  }
  const feed = el('img', { id: 'feed', class: 'feed', alt: 'Live phone screen' });
  stage.prepend(feed);
  return { video: null, feed };
}

const media = buildMedia();

const dom = {
  stage: $('#stage'), video: media.video, feed: media.feed, overlay: $('#overlay'),
  idle: $('#idle'), idleTitle: $('#idleTitle'), idleText: $('#idleText'), idleExtra: $('#idleExtra'),
  start: $('#startBtn'), stop: $('#stopBtn'),
  banner: $('#banner'), bannerWho: $('#bannerWho'),
  inset: $('#inset'), insetCanvas: $('#inset canvas'), insetLabel: $('#insetLabel'), insetGain: $('#insetGain'),
  filmstrip: $('#filmstrip'), targets: $('#targets'), log: $('#log'),
  sourcePane: $('#sourcePane'), settings: $('#settings'),
  modal: $('#modal'), modalSheet: $('#modalSheet'),
};

const state = {
  settings: {},
  schema: {},
  status: null,
  stats: {},
  tracks: [],
  focus: null,
  logLevel: store.get('logLevel', 'info'),
  logPaused: false,
  logQuery: '',
  events: [],
  alertCount: 0,
  serial: store.get('serial', ''),
  cameraId: store.get('cameraId', ''),
  running: false,
};

const overlay = new Overlay(dom.overlay);
const source = MODE === 'webcam' ? new WebcamSource(dom.video) : new PhoneSource(dom.feed);

// ---------------------------------------------------------------- boot ---
function boot() {
  console.info(`SkyGuard console build ${BUILD} (${MODE} mode)`);
  $('#modeTag').textContent = MODE;
  $(MODE === 'webcam' ? '#tabWebcam' : '#tabPhone').classList.add('active');
  $('#sourceTab').textContent = MODE === 'webcam' ? 'Camera' : 'Phone';
  document.title = `SkyGuard — ${MODE === 'webcam' ? 'webcam' : 'phone'}`;

  wireStage();
  wireTabs();
  wireLog();
  wireSource();
  wireKeys();
  overlay.start();

  connectEvents();
  refreshStatus();
  refreshAlerts();
  setInterval(refreshStatus, 4000);
  loadSettings();
}

// --------------------------------------------------------------- source ---
function wireStage() {
  dom.start.addEventListener('click', () => start());
  dom.stop.addEventListener('click', () => stop());

  source.addEventListener('result', (event) => onResult(event.detail));
  source.addEventListener('alert', (event) => onAlert(event.detail));
  source.addEventListener('zoom', (event) => onZoom(event.detail));
  source.addEventListener('state', (event) => onSourceState(event.detail));
  source.addEventListener('link', (event) => {
    if (!event.detail.up && state.running) setChip('#hudLive', 'reconnecting…');
  });

  if (MODE === 'phone') source.connect();

  dom.stage.addEventListener('click', (event) => {
    // Clicking a target locks the overlay highlight on it.
    const rect = dom.stage.getBoundingClientRect();
    const hit = pickTrack(event.clientX - rect.left, event.clientY - rect.top);
    setFocus(hit ? hit.id : null);
  });

  $('#labelsBtn').addEventListener('click', () => {
    overlay.showLabels = !overlay.showLabels;
    $('#labelsBtn').classList.toggle('ghost', overlay.showLabels);
  });
  $('#trailsBtn').addEventListener('click', () => {
    overlay.showTrails = !overlay.showTrails;
    $('#trailsBtn').classList.toggle('ghost', overlay.showTrails);
  });
  $('#fsBtn').addEventListener('click', toggleFullscreen);
  $('#helpBtn').addEventListener('click', showHelp);
  dom.modal.addEventListener('click', (event) => {
    if (event.target === dom.modal) dom.modal.hidden = true;
  });
}

async function start() {
  dom.start.disabled = true;
  try {
    const result = await source.start(
      MODE === 'phone' ? { serial: state.serial } : { deviceId: state.cameraId },
    );
    if (result && result.started === false) {
      toast(result.reason || 'Could not start', 'error', 6000);
      renderSourcePane();
    }
  } catch (error) {
    const message = error.message || String(error);
    toast(message, 'error', 7000);
    dom.idleTitle.textContent = 'Could not start';
    dom.idleText.textContent = message;
  } finally {
    dom.start.disabled = false;
    refreshStatus();
  }
}

async function stop() {
  dom.stop.disabled = true;
  try { await source.stop(); } catch (error) { toast(String(error), 'error'); }
  dom.stop.disabled = false;
  refreshStatus();
}

function onSourceState(detail) {
  state.running = !!detail.running;
  dom.start.disabled = state.running;
  dom.stop.disabled = !state.running;
  dom.idle.hidden = state.running;
  $$('.hud .chip').forEach((chip) => { chip.hidden = !state.running; });
  if (!state.running) {
    overlay.clear();
    state.tracks = [];
    renderTargets();
    if (detail.error) {
      dom.idleTitle.textContent = 'Could not start';
      dom.idleText.textContent = detail.error;
    }
  } else {
    dom.idleTitle.textContent = 'Ready when you are';
    dom.idleText.textContent = 'Press Start to begin watching the feed.';
    if (detail.label) setChip('#hudSource', detail.label);
    // Reloading the page while the phone stream is already running gets here
    // through the status poll rather than through start(), so the preview
    // needs attaching explicitly or the stage stays empty.
    if (MODE === 'phone' && !dom.feed.getAttribute('src')) source.attachFeed();
  }
  renderSourcePane();
}

function onResult(payload) {
  state.tracks = payload.tracks || [];
  state.stats = payload.stats || {};
  overlay.update(state.tracks, payload.frame_w, payload.frame_h);
  renderTargets();
  renderStats(payload);
  if (payload.capture) state.capture = payload.capture;
}

function onZoom(zoom) {
  if (!zoom || !zoom.rect) return;
  overlay.setZoom({ rect: zoom.rect, label: zoom.label || zoom.reason, gain: zoom.zoom });
  showInset(zoom);
  renderZoomCard(zoom);
}

function onAlert(payload) {
  state.alertCount += 1;
  $('#mAlerts').textContent = state.alertCount;
  dom.bannerWho.textContent = `target ${payload.track_id ?? '?'} · ${fmt.pct(payload.max_conf)}${payload.zoomed ? ' · zoom confirmed' : ''}`;
  dom.banner.classList.add('show');
  dom.stage.classList.add('alarm');
  setTimeout(() => dom.banner.classList.remove('show'), 3200);
  setTimeout(() => dom.stage.classList.remove('alarm'), 1100);
  alarm();
  addShot(payload);
}

// ---------------------------------------------------------------- stage ---
function pickTrack(x, y) {
  const rect = dom.stage.getBoundingClientRect();
  const [sw, sh] = source.naturalSize();
  if (!sw) return null;
  const scale = Math.min(rect.width / sw, rect.height / sh);
  const ox = (rect.width - sw * scale) / 2;
  const oy = (rect.height - sh * scale) / 2;
  const px = (x - ox) / scale;
  const py = (y - oy) / scale;
  // A generous margin: the boxes are small and this is often a touch screen.
  const pad = 14;
  return state.tracks.find((track) => {
    const [x1, y1, x2, y2] = track.box;
    return px >= x1 - pad && px <= x2 + pad && py >= y1 - pad && py <= y2 + pad;
  }) || null;
}

function setFocus(id) {
  state.focus = state.focus === id ? null : id;
  overlay.focus = state.focus;
  renderTargets();
}

function showInset(zoom) {
  const canvas = dom.insetCanvas;
  const [x1, y1, x2, y2] = zoom.rect;
  const aspect = Math.max(1, y2 - y1) / Math.max(1, x2 - x1);
  canvas.height = Math.round(canvas.width * clamp(aspect, 0.4, 1.6));
  const drawn = source.drawInset(canvas, zoom.rect);
  if (!drawn) return;
  dom.insetLabel.textContent = zoom.label || zoom.reason || 'second look';
  dom.insetGain.textContent = zoom.zoom ? `${zoom.zoom.toFixed(1)}x detail` : '';
  dom.inset.classList.add('show');
  clearTimeout(showInset.timer);
  showInset.timer = setTimeout(() => dom.inset.classList.remove('show'), 2600);
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else dom.stage.requestFullscreen?.().catch(() => {});
}

// ------------------------------------------------------------- rendering ---
function setChip(selector, text, kind) {
  const node = $(selector);
  if (!node) return;
  node.innerHTML = '';
  if (kind === 'live') node.append(el('span', { class: 'dot on pulse' }));
  node.append(document.createTextNode(text));
}

function renderStats(payload) {
  const stats = payload.stats || {};
  // A fresh result is proof the feed is alive, whatever the last poll thought.
  $('#hudLive').className = 'chip live';
  setChip('#hudLive', 'LIVE', 'live');
  setChip('#hudFps', `${fmt.fps(stats.detect_fps)} det/s`);
  setChip('#hudLatency', fmt.ms(stats.latency_ms));
  setChip('#hudSize', `${stats.imgsz}px${stats.imgsz_auto ? ' auto' : ''}`);
  setChip('#hudTargets', `${stats.tracks_active || 0} target${stats.tracks_active === 1 ? '' : 's'}`);
  setChip('#hudSource', `${payload.frame_w}x${payload.frame_h}`);

  const detect = $('#mDetect');
  detect.textContent = fmt.fps(stats.detect_fps);
  detect.className = `v ${stats.detect_fps >= 3 ? 'good' : stats.detect_fps >= 1.5 ? 'warn' : 'bad'}`;
  const latency = $('#mLatency');
  latency.textContent = fmt.ms(stats.latency_ms);
  latency.className = `v ${stats.latency_ms <= 200 ? 'good' : stats.latency_ms <= 450 ? 'warn' : 'bad'}`;
  $('#mAlerts').textContent = stats.alerts ?? state.alertCount;

  $('#pSize').textContent = `${stats.imgsz}px ${stats.imgsz_auto ? '(auto)' : '(fixed)'}`;
  $('#pFrames').textContent = `${stats.frames ?? 0}`;
  $('#pDropped').textContent = `${stats.dropped ?? 0}`;
  // For the phone the true capture rate comes from the capture thread; the
  // pipeline only ever sees the frames it had time to examine.
  const captureFps = payload.capture ? payload.capture.fps : stats.capture_fps;
  $('#pCapture').textContent = `${fmt.fps(captureFps)} fps`;
  $('#pUptime').textContent = fmt.dur(stats.uptime);

  const zoom = stats.zoom_stats || {};
  $('#zPasses').textContent = zoom.passes ?? 0;
  $('#zHits').textContent = zoom.hits ?? 0;
  $('#zNew').textContent = zoom.promotions ?? 0;
  $('#zSweep').textContent = zoom.sweep ?? '—';
}

function renderZoomCard(zoom) {
  const node = $('#zoomState');
  node.innerHTML = '';
  node.append(el('span', { class: 'dot on' }), document.createTextNode(zoom.label || zoom.reason || 'looking'));
  node.className = 'chip ok';
  $('#zoomGain').textContent = zoom.zoom ? `${zoom.zoom.toFixed(1)}x detail` : '';
  clearTimeout(renderZoomCard.timer);
  renderZoomCard.timer = setTimeout(() => {
    node.className = 'chip';
    node.innerHTML = '';
    node.append(el('span', { class: 'dot off' }), document.createTextNode('idle'));
  }, 2600);
}

function renderTargets() {
  $('#countTargets').textContent = state.tracks.length;
  if (!state.tracks.length) {
    dom.targets.innerHTML = '';
    dom.targets.append(el('div', { class: 'card muted tiny', text: state.running ? 'Nothing in view.' : 'Not running.' }));
    return;
  }
  const ordered = [...state.tracks].sort((a, b) => (b.conf || 0) - (a.conf || 0));
  dom.targets.innerHTML = '';
  for (const track of ordered) {
    const conf = Math.max(track.conf || 0, track.zoom_conf || 0);
    const node = el('div', {
      class: `target ${track.state}${state.focus === track.id ? ' focus' : ''}`,
      onclick: () => setFocus(track.id),
      title: 'Click to highlight on the stage',
    },
      el('span', { class: 'id', text: `#${track.id}` }),
      el('span', { class: 'name', text: track.state === 'lost' ? 'coasting' : 'drone' }),
      el('span', { class: 'conf', text: fmt.pct(conf) }),
      el('span', { class: 'meta' },
        el('span', { text: `${fmt.dur(track.age)} old` }),
        el('span', { text: `peak ${fmt.pct(track.peak)}` }),
        track.inspections ? el('span', { text: `${track.inspections} look${track.inspections === 1 ? '' : 's'}` }) : null,
        track.zoomed ? el('span', { class: 'badge zoom', text: 'zoom' }) : null,
        track.alerted ? el('span', { class: 'badge alert', text: 'alert' }) : null,
      ),
      el('span', { class: 'bar' }, el('i', { style: { width: `${Math.round(conf * 100)}%` } })),
    );
    dom.targets.append(node);
  }
}

// ------------------------------------------------------------------ log ---
function connectEvents() {
  const socket = new Socket('/ws/events');
  socket.addEventListener('json', (event) => {
    const payload = event.detail;
    if (payload.type === 'events') payload.events.forEach(addEvent);
    else if (payload.type === 'event') addEvent(payload.event);
  });
  socket.addEventListener('close', () => setChip('#chipModel', 'server offline'));
  socket.connect();
}

const LEVEL_RANK = { debug: 0, info: 1, warning: 2, error: 3 };

function addEvent(event) {
  state.events.push(event);
  if (state.events.length > 1200) state.events.splice(0, 400);
  $('#countLog').textContent = state.events.length;
  if (state.logPaused || !passesFilter(event)) return;
  appendEvent(event);
}

function passesFilter(event) {
  if (LEVEL_RANK[event.level] < LEVEL_RANK[state.logLevel]) return false;
  if (!state.logQuery) return true;
  const needle = state.logQuery.toLowerCase();
  return `${event.message} ${event.kind} ${event.source}`.toLowerCase().includes(needle);
}

function appendEvent(event) {
  const atBottom = dom.log.scrollTop + dom.log.clientHeight >= dom.log.scrollHeight - 40;
  const data = event.data && Object.keys(event.data).length
    ? Object.entries(event.data)
        .filter(([, value]) => value !== null && value !== '')
        .map(([key, value]) => `${key}=${Array.isArray(value) ? `[${value}]` : value}`)
        .join('  ')
    : '';
  dom.log.append(el('div', { class: `entry ${event.level}` },
    el('span', { class: 't', text: fmt.time(event.ts) }),
    el('span', { class: 'm' },
      el('span', { class: 'k', text: event.kind }),
      document.createTextNode(event.message),
      data ? el('div', { class: 'data', text: data }) : null,
    ),
  ));
  while (dom.log.children.length > 600) dom.log.firstChild.remove();
  if (atBottom) dom.log.scrollTop = dom.log.scrollHeight;
}

function redrawLog() {
  dom.log.innerHTML = '';
  state.events.filter(passesFilter).slice(-400).forEach(appendEvent);
  dom.log.scrollTop = dom.log.scrollHeight;
}

function wireLog() {
  $$('#logFilters button').forEach((button) => {
    button.classList.toggle('on', button.dataset.level === state.logLevel);
    button.addEventListener('click', () => {
      state.logLevel = button.dataset.level;
      store.set('logLevel', state.logLevel);
      $$('#logFilters button').forEach((other) => other.classList.toggle('on', other === button));
      redrawLog();
    });
  });
  $('#logSearch').addEventListener('input', debounce((event) => {
    state.logQuery = event.target.value.trim();
    redrawLog();
  }, 180));
  $('#logPause').addEventListener('click', () => {
    state.logPaused = !state.logPaused;
    $('#logPause').textContent = state.logPaused ? 'Resume' : 'Pause';
    $('#logPause').classList.toggle('ghost', !state.logPaused);
    if (!state.logPaused) redrawLog();
  });
  $('#logClear').addEventListener('click', () => { state.events = []; redrawLog(); });
  $('#logSave').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(state.events, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = el('a', { href: url, download: `skyguard-log-${new Date().toISOString().slice(0, 19).replace(/:/g, '')}.json` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}

// ----------------------------------------------------------- alert shots ---
async function refreshAlerts() {
  try {
    const alerts = await api('/api/alerts?limit=14');
    dom.filmstrip.innerHTML = '';
    if (!alerts.length) {
      dom.filmstrip.append(el('span', { class: 'empty', text: 'Alert snapshots appear here.' }));
      return;
    }
    alerts.forEach((alert) => dom.filmstrip.append(shotNode(alert)));
  } catch { /* the panel is optional */ }
}

function shotNode(alert) {
  const label = `${fmt.pct(alert.max_conf)} · ${relativeTime(alert.timestamp || alert.ts)}`;
  if (!alert.snapshot) {
    return el('div', {
      class: 'shot noimg', title: label, onclick: () => showAlert(alert),
    }, el('span', { text: label }));
  }
  return el('div', { class: 'shot', title: label, onclick: () => showAlert(alert) },
    el('img', { src: `/api/snapshots/${alert.snapshot}`, alt: 'alert snapshot', loading: 'lazy' }),
    el('span', { class: 'cap', text: fmt.pct(alert.max_conf) }),
  );
}

function addShot(payload) {
  if (dom.filmstrip.querySelector('.empty')) dom.filmstrip.innerHTML = '';
  dom.filmstrip.prepend(shotNode(payload));
  while (dom.filmstrip.children.length > 16) dom.filmstrip.lastChild.remove();
}

function showAlert(alert) {
  dom.modalSheet.innerHTML = '';
  dom.modalSheet.append(
    el('h2', { text: `Alert · target ${alert.track_id ?? '?'}` }),
    alert.snapshot ? el('img', { src: `/api/snapshots/${alert.snapshot}`, alt: 'alert snapshot' }) : null,
    el('dl', { class: 'kv', style: { marginTop: '14px' } },
      el('dt', { text: 'When' }), el('dd', { text: new Date(alert.timestamp || alert.ts).toLocaleString() }),
      el('dt', { text: 'Confidence' }), el('dd', { text: fmt.pct(alert.max_conf) }),
      el('dt', { text: 'Source' }), el('dd', { text: alert.source || MODE }),
      el('dt', { text: 'Confirmed by zoom' }), el('dd', { text: alert.zoomed ? 'yes' : 'no' }),
      el('dt', { text: 'Tracked for' }), el('dd', { text: fmt.dur(alert.duration) }),
    ),
    el('div', { class: 'row', style: { marginTop: '16px' } },
      el('button', { class: 'btn small', onclick: () => { dom.modal.hidden = true; } }, 'Close'),
      el('a', { class: 'btn small', href: '/api/alerts.csv', download: '' }, 'Export all as CSV'),
    ),
  );
  dom.modal.hidden = false;
}

// --------------------------------------------------------------- status ---
async function refreshStatus() {
  try {
    const status = await api('/api/status');
    state.status = status;
    const ready = status.model_ready;
    const chip = $('#chipModel');
    chip.className = `chip ${ready ? 'ok' : 'warn'}`;
    chip.innerHTML = '';
    chip.append(
      el('span', { class: `dot ${ready ? 'on' : 'busy pulse'}` }),
      document.createTextNode(ready ? 'model ready' : 'loading model…'),
    );
    // The console and the server ship together. If they disagree, this page
    // came out of the browser cache and none of the current code is running -
    // which otherwise just looks like a broken app.
    if (status.version && status.version !== BUILD && !refreshStatus.warned) {
      refreshStatus.warned = true;
      toast(`This page is an old cached copy (console ${BUILD}, server ${status.version}). `
            + 'Press Ctrl+Shift+R to load the current one.', 'error', 30000);
    }
    const model = status.model || {};
    const WORDS = {
      loading: ['Loading the model', 'Reading the weights from disk.'],
      warming: ['Warming up', 'The first few inferences are always the slowest — getting them out of the way.'],
      measuring: ['Measuring this machine', 'Timing the detector so the input size matches what your hardware can keep up with.'],
      failed: ['The model could not be loaded', 'Check the log tab for what went wrong.'],
    };
    chip.lastChild.textContent = ready ? 'model ready' : `${model.state || 'loading'}…`;
    $('#chipDevice').textContent = `${(model.device || '?').toUpperCase()} · ${model.backend || 'pt'} · ${model.threads || '?'} thr`;
    dom.start.disabled = state.running || !ready;
    if (!ready && WORDS[model.state]) {
      [dom.idleTitle.textContent, dom.idleText.textContent] = WORDS[model.state];
    }
    if (MODE === 'phone' && status.phone) {
      const running = status.phone.running;
      if (running !== state.running) onSourceState({ running });
      if (running && status.phone.capture) {
        state.capture = status.phone.capture;
        // Detection updates stop arriving when the phone stops sending, so the
        // HUD would otherwise just freeze on its last good numbers.
        const stalled = state.capture.stale_ms > 3000;
        const live = $('#hudLive');
        live.className = `chip ${stalled ? 'bad' : 'live'}`;
        live.innerHTML = '';
        live.append(
          el('span', { class: `dot ${stalled ? 'busy' : 'on'} pulse` }),
          document.createTextNode(stalled ? 'NO SIGNAL' : 'LIVE'),
        );
      }
    }
    renderSourcePane();
  } catch {
    $('#chipModel').className = 'chip bad';
    $('#chipModel').textContent = 'server unreachable';
  }
}

// ---------------------------------------------------------- source pane ---
function wireSource() { renderSourcePane(); }

function renderSourcePane() {
  if (MODE === 'phone') renderPhonePane();
  else renderCameraPane();
}

function renderPhonePane() {
  const status = state.status || {};
  const tools = status.tools || {};
  const pane = dom.sourcePane;
  pane.innerHTML = '';

  if (tools.problems && tools.problems.length) {
    for (const problem of tools.problems) {
      pane.append(el('div', { class: 'notice' },
        el('b', { text: 'Not ready' }),
        document.createTextNode(problem),
        /adb/i.test(problem) && !tools.adb
          ? el('code', { text: 'winget install --id Google.PlatformTools' }) : null,
        /ffmpeg/i.test(problem) && !tools.ffmpeg
          ? el('code', { text: 'winget install "FFmpeg (Essentials Build)"' }) : null,
      ));
    }
  } else {
    pane.append(el('div', { class: 'notice ok' },
      el('b', { text: 'Ready' }),
      document.createTextNode('Phone found and both tools are installed.')));
  }

  pane.append(el('div', { class: 'section' },
    el('h3', {}, 'Devices'),
    ...(tools.devices && tools.devices.length
      ? tools.devices.map((device) => el('div', {
          class: `device ${state.serial === device.serial ? 'sel' : ''}`,
          onclick: () => { state.serial = device.serial; store.set('serial', device.serial); renderSourcePane(); },
        },
        el('span', { class: `dot ${device.usable ? 'on' : 'off'}` }),
        el('span', { class: 'info' },
          el('b', { text: device.model || device.serial }),
          el('span', { text: `${device.serial} · ${device.state}${device.display ? ` · ${device.display}` : ''}` }),
        ),
      ))
      : [el('div', { class: 'card muted tiny', text: 'No devices. Connect the phone by USB with USB debugging on.' })]),
    el('div', { class: 'row', style: { marginTop: '8px' } },
      el('button', { class: 'btn small', onclick: refreshStatus }, 'Refresh'),
      el('button', { class: 'btn small ghost', onclick: goWireless }, 'Switch to Wi-Fi'),
    ),
  ));

  const capture = state.capture || (status.phone && status.phone.capture) || {};
  pane.append(el('div', { class: 'section' },
    el('h3', {}, 'Capture'),
    el('div', { class: 'card' }, el('dl', { class: 'kv' },
      el('dt', { text: 'Resolution' }), el('dd', { text: capture.width ? `${capture.width}x${capture.height}` : '—' }),
      el('dt', { text: 'Frames' }), el('dd', { text: capture.frames ?? '—' }),
      el('dt', { text: 'Reconnects' }), el('dd', { text: capture.restarts ?? 0 }),
      el('dt', { text: 'Data read' }), el('dd', { text: capture.megabytes ? `${capture.megabytes} MB` : '—' }),
      el('dt', { text: 'Last frame' }), el('dd', { text: capture.stale_ms != null ? fmt.ms(capture.stale_ms) + ' ago' : '—' }),
    )),
    el('p', { class: 'tiny dim', style: { marginTop: '8px' } },
      'Screen recording stops itself every three minutes; SkyGuard reconnects automatically, '
      + 'so a reconnect count above zero is normal on a long flight.'),
  ));
}

async function goWireless() {
  toast('Asking the phone to accept ADB over Wi-Fi…');
  try {
    const result = await api('/api/phone/wireless', { method: 'POST', body: { serial: state.serial } });
    if (result.ok) {
      state.serial = result.serial;
      store.set('serial', result.serial);
      toast(`Connected over Wi-Fi as ${result.serial}. You can unplug the cable.`, 'ok', 8000);
    } else {
      toast(result.error || 'Could not switch to Wi-Fi', 'error', 7000);
    }
  } catch (error) {
    toast(String(error.message || error), 'error');
  }
  refreshStatus();
}

async function renderCameraPane() {
  const pane = dom.sourcePane;
  const cameras = await source.listCameras();
  pane.innerHTML = '';

  pane.append(el('div', { class: 'section' },
    el('h3', {}, 'Camera'),
    cameras.length
      ? el('select', {
          onchange: (event) => {
            state.cameraId = event.target.value;
            store.set('cameraId', state.cameraId);
            if (state.running) { source.stop().then(() => start()); }
          },
        }, ...cameras.map((camera, index) => el('option', {
          value: camera.deviceId,
          selected: camera.deviceId === state.cameraId,
        }, camera.label || `Camera ${index + 1}`)))
      : el('div', { class: 'card muted tiny', text: 'Camera names appear once you have allowed access.' }),
    el('label', { class: 'toggle', style: { marginTop: '10px' } },
      el('input', {
        type: 'checkbox',
        checked: store.get('mirror', false),
        onchange: (event) => {
          store.set('mirror', event.target.checked);
          dom.video.classList.toggle('mirror', event.target.checked);
        },
      }),
      el('span', { class: 'track' }),
      el('span', { text: 'Mirror the picture' }),
    ),
  ));

  const track = source.stream && source.stream.getVideoTracks()[0];
  const settings = track ? track.getSettings() : {};
  const stats = source.stats();
  pane.append(el('div', { class: 'section' },
    el('h3', {}, 'Link'),
    el('div', { class: 'card' }, el('dl', { class: 'kv' },
      el('dt', { text: 'Camera resolution' }),
      el('dd', { text: settings.width ? `${settings.width}x${settings.height}` : '—' }),
      el('dt', { text: 'Sent to detector' }), el('dd', { text: `${stats.sendWidth}px wide` }),
      el('dt', { text: 'Frames sent' }), el('dd', { text: stats.sent }),
      el('dt', { text: 'Uploaded' }), el('dd', { text: fmt.bytes(stats.uploaded) }),
    )),
    el('p', { class: 'tiny dim', style: { marginTop: '8px' } },
      'The browser sends a small frame for the full-frame pass and, when the detector asks for one, '
      + 'a sharp crop of the region it wants a closer look at - straight from the camera at full resolution.'),
  ));

  dom.video.classList.toggle('mirror', store.get('mirror', false));
}

// -------------------------------------------------------------- settings ---
const PRESETS = {
  saver: {
    target_infer_fps: 3, imgsz_max: 256, adaptive_imgsz: true, zoom_max_passes: 1,
    zoom_imgsz: 256, sweep_enabled: false, preview_max_fps: 8, preview_width: 720,
  },
  balanced: {
    target_infer_fps: 5, imgsz_max: 448, adaptive_imgsz: true, zoom_max_passes: 1,
    zoom_imgsz: 320, sweep_enabled: true, preview_max_fps: 12, preview_width: 960,
  },
  detail: {
    target_infer_fps: 3, imgsz_max: 640, adaptive_imgsz: true, zoom_max_passes: 2,
    zoom_imgsz: 448, sweep_enabled: true, preview_max_fps: 12, preview_width: 1280,
  },
};

async function loadSettings() {
  try {
    const { settings, schema } = await api('/api/config');
    state.settings = settings;
    state.schema = schema;
    renderSettings();
  } catch (error) {
    dom.settings.append(el('div', { class: 'notice bad', text: `Could not load settings: ${error.message}` }));
  }
}

const pushSettings = debounce(async (changes) => {
  try {
    const result = await api('/api/config', { method: 'POST', body: changes });
    state.settings = result.settings;
  } catch (error) {
    toast(`Could not save: ${error.message}`, 'error');
  }
}, 220);

function renderSettings() {
  dom.settings.innerHTML = '';
  const groups = new Map();
  for (const [key, meta] of Object.entries(state.schema)) {
    if (!(key in state.settings)) continue;
    if (!groups.has(meta.group)) groups.set(meta.group, []);
    groups.get(meta.group).push([key, meta]);
  }

  for (const [group, fields] of groups) {
    const section = el('div', { class: 'section' }, el('h3', {}, group));
    for (const [key, meta] of fields) section.append(settingField(key, meta));
    dom.settings.append(section);
  }

  $$('.presets .btn').forEach((button) => {
    button.onclick = async () => {
      await pushPreset(PRESETS[button.dataset.preset]);
      toast(`Applied the ${button.textContent.toLowerCase()} preset`, 'ok');
    };
  });
  $('#resetSettings').onclick = async () => {
    await pushPreset(PRESETS.balanced);
    toast('Back to the balanced defaults', 'ok');
  };
}

async function pushPreset(preset) {
  if (!preset) return;
  const result = await api('/api/config', { method: 'POST', body: preset });
  state.settings = result.settings;
  renderSettings();
}

function settingField(key, meta) {
  const value = state.settings[key];
  const field = el('div', { class: 'field' });

  if (typeof value === 'boolean') {
    field.append(el('label', { class: 'toggle' },
      el('input', {
        type: 'checkbox', checked: value,
        onchange: (event) => {
          state.settings[key] = event.target.checked;
          pushSettings({ [key]: event.target.checked });
        },
      }),
      el('span', { class: 'track' }),
      el('span', { text: meta.label || key }),
    ));
  } else if (meta.choices) {
    field.append(
      el('label', {}, meta.label || key),
      el('select', {
        onchange: (event) => { state.settings[key] = event.target.value; pushSettings({ [key]: event.target.value }); },
      }, ...meta.choices.map((choice) => el('option', { value: choice, selected: choice === value }, choice))),
    );
  } else {
    const readout = el('span', { class: 'val', text: format(value, meta) });
    field.append(
      el('label', {}, el('span', { text: meta.label || key }), readout),
      el('input', {
        type: 'range',
        min: meta.min ?? 0, max: meta.max ?? 100, step: meta.step ?? 1, value,
        oninput: (event) => { readout.textContent = format(Number(event.target.value), meta); },
        onchange: (event) => {
          const next = Number(event.target.value);
          state.settings[key] = next;
          pushSettings({ [key]: next });
        },
      }),
    );
  }
  if (meta.hint) field.append(el('div', { class: 'hint', text: meta.hint }));
  return field;
}

function format(value, meta) {
  if (typeof value !== 'number') return String(value);
  if ((meta.step ?? 1) < 1) return value.toFixed(2);
  return String(Math.round(value));
}

// ------------------------------------------------------------------ tabs ---
function wireTabs() {
  const wanted = store.get('pane', 'targets');
  $$('.tab').forEach((tab) => {
    tab.addEventListener('click', () => selectPane(tab.dataset.pane));
    if (tab.dataset.pane === wanted) selectPane(wanted);
  });
}

function selectPane(name) {
  $$('.tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.pane === name));
  $$('.pane').forEach((pane) => { pane.hidden = pane.dataset.pane !== name; });
  store.set('pane', name);
  if (name === 'source') renderSourcePane();
  if (name === 'log') dom.log.scrollTop = dom.log.scrollHeight;
}

// -------------------------------------------------------------- keyboard ---
function wireKeys() {
  document.addEventListener('keydown', (event) => {
    if (event.target.matches('input, select, textarea')) return;
    const key = event.key.toLowerCase();
    if (key === ' ') { event.preventDefault(); state.running ? stop() : start(); }
    else if (key === 'f') toggleFullscreen();
    else if (key === 'l') $('#labelsBtn').click();
    else if (key === 't') $('#trailsBtn').click();
    else if (key === 'z') {
      const next = !state.settings.zoom_enabled;
      state.settings.zoom_enabled = next;
      pushSettings({ zoom_enabled: next });
      toast(`Second look ${next ? 'on' : 'off'}`, next ? 'ok' : '');
    }
    else if (key === 'p') $('#logPause').click();
    else if (key === '1') selectPane('targets');
    else if (key === '2') selectPane('log');
    else if (key === '3') selectPane('source');
    else if (key === '4') selectPane('settings');
    else if (key === '?' || (key === '/' && event.shiftKey)) showHelp();
    else if (key === 'escape') dom.modal.hidden = true;
  });
}

function showHelp() {
  dom.modalSheet.innerHTML = '';
  const keys = [
    ['Space', 'Start or stop the source'],
    ['F', 'Fullscreen the stage'],
    ['L / T', 'Toggle labels / motion trails'],
    ['Z', 'Toggle the zoomed second look'],
    ['P', 'Pause the log'],
    ['1 – 4', 'Switch side panel'],
    ['Click a box', 'Highlight that target'],
  ];
  dom.modalSheet.append(
    el('h2', { text: `Keyboard` }),
    el('div', { class: 'keys' }, ...keys.flatMap(([key, what]) => [el('kbd', { text: key }), el('span', { text: what })])),
    el('h2', { text: 'How detection works', style: { marginTop: '20px' } }),
    el('p', { class: 'muted', text:
      'Every frame goes through the detector at a small input size, chosen automatically to keep the '
      + 'frame rate steady on this machine. Anything uncertain - a weak detection, a target that just '
      + 'vanished, or when the frame is empty, a patrolling tile - is then cropped out of the '
      + 'full-resolution picture and run again at high detail. That second pass is what catches drones '
      + 'too far away to show up in the full-frame pass.' }),
    el('div', { class: 'row', style: { marginTop: '16px' } },
      el('button', { class: 'btn small', onclick: () => { dom.modal.hidden = true; } }, 'Close'),
      el('a', { class: 'btn small ghost', href: '/api/diagnostics', target: '_blank' }, 'Diagnostics'),
      el('span', { class: 'tiny dim', style: { marginLeft: 'auto' } },
        `console ${BUILD} · server ${(state.status || {}).version || '?'}`),
    ),
  );
  dom.modal.hidden = false;
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden && MODE === 'webcam' && state.running) source.pump();
});

boot();
