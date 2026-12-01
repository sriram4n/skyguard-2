// Small helpers shared by the console pages. No dependencies, no build step.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'html') node.innerHTML = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'style' && typeof value === 'object') Object.assign(node.style, value);
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

export const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
export const lerp = (a, b, t) => a + (b - a) * t;

export const fmt = {
  pct: (v) => `${Math.round((v || 0) * 100)}%`,
  ms: (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)}s` : `${Math.round(v || 0)}ms`),
  fps: (v) => (v >= 10 ? Math.round(v) : (v || 0).toFixed(1)),
  time: (ts) => new Date(ts).toLocaleTimeString(undefined, { hour12: false }),
  clock: (ts) => new Date(ts).toLocaleTimeString(undefined, { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' }),
  dur: (s) => {
    s = Math.max(0, Math.round(s || 0));
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
    return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  },
  bytes: (n) => {
    if (!n) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    const i = Math.min(Math.floor(Math.log(n) / Math.log(1024)), units.length - 1);
    return `${(n / 1024 ** i).toFixed(i ? 1 : 0)} ${units[i]}`;
  },
};

export const store = {
  get(key, fallback) {
    try {
      const raw = localStorage.getItem(`skyguard.${key}`);
      return raw === null ? fallback : JSON.parse(raw);
    } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(`skyguard.${key}`, JSON.stringify(value)); } catch { /* private mode */ }
  },
};

// --- sound -----------------------------------------------------------------
let audio = null;
function ctx() {
  if (!audio) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return null;
    audio = new Ctor();
  }
  if (audio.state === 'suspended') audio.resume().catch(() => {});
  return audio;
}

/** Two short rising tones - audible over rotor noise, not startling. */
export function alarm(volume = 0.18) {
  const ac = ctx();
  if (!ac) return;
  const now = ac.currentTime;
  [0, 0.18].forEach((offset, index) => {
    const osc = ac.createOscillator();
    const gain = ac.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(index ? 1320 : 880, now + offset);
    gain.gain.setValueAtTime(0, now + offset);
    gain.gain.linearRampToValueAtTime(volume, now + offset + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.15);
    osc.connect(gain).connect(ac.destination);
    osc.start(now + offset);
    osc.stop(now + offset + 0.17);
  });
}

export function blip(freq = 660, volume = 0.06) {
  const ac = ctx();
  if (!ac) return;
  const now = ac.currentTime;
  const osc = ac.createOscillator();
  const gain = ac.createGain();
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(volume, now);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
  osc.connect(gain).connect(ac.destination);
  osc.start(now);
  osc.stop(now + 0.1);
}

// --- toasts ----------------------------------------------------------------
export function toast(message, kind = '', ttl = 4200) {
  let host = $('#toasts');
  if (!host) {
    host = el('div', { id: 'toasts' });
    document.body.append(host);
  }
  const node = el('div', { class: `toast ${kind}`, text: message });
  host.append(node);
  setTimeout(() => {
    node.style.transition = 'opacity .3s, transform .3s';
    node.style.opacity = '0';
    node.style.transform = 'translateY(6px)';
    setTimeout(() => node.remove(), 320);
  }, ttl);
  return node;
}

// --- network ---------------------------------------------------------------
export async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
    ...options,
    body: options.body && typeof options.body !== 'string' ? JSON.stringify(options.body) : options.body,
  });
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {
    const detail = (data && data.detail) || response.statusText;
    throw new Error(typeof detail === 'string' ? detail : `HTTP ${response.status}`);
  }
  return data;
}

export const wsUrl = (path) =>
  `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`;

/** A websocket that reconnects with backoff and reports its state. */
export class Socket extends EventTarget {
  constructor(path, { binaryType = 'blob', retry = true } = {}) {
    super();
    this.path = path;
    this.binaryType = binaryType;
    this.retry = retry;
    this.ws = null;
    this.attempt = 0;
    this.closed = false;
  }

  connect() {
    this.closed = false;
    const ws = new WebSocket(wsUrl(this.path));
    ws.binaryType = this.binaryType;
    this.ws = ws;
    ws.onopen = () => {
      this.attempt = 0;
      this.dispatchEvent(new CustomEvent('open'));
    };
    ws.onmessage = (event) => {
      if (typeof event.data === 'string') {
        let payload;
        try { payload = JSON.parse(event.data); } catch { return; }
        this.dispatchEvent(new CustomEvent('json', { detail: payload }));
      } else {
        this.dispatchEvent(new CustomEvent('binary', { detail: event.data }));
      }
    };
    ws.onerror = () => this.dispatchEvent(new CustomEvent('failed'));
    ws.onclose = () => {
      this.ws = null;
      this.dispatchEvent(new CustomEvent('close'));
      if (this.retry && !this.closed) {
        const wait = Math.min(500 * 2 ** this.attempt++, 8000);
        setTimeout(() => !this.closed && this.connect(), wait);
      }
    };
    return this;
  }

  get open() { return this.ws && this.ws.readyState === WebSocket.OPEN; }

  send(data) {
    if (!this.open) return false;
    // Blob counts as binary too. Miss it and every frame goes out as the
    // string "{}" instead of a picture, which looks exactly like a camera
    // that never started.
    const binary = typeof data === 'string'
      || data instanceof ArrayBuffer
      || ArrayBuffer.isView(data)
      || (typeof Blob !== 'undefined' && data instanceof Blob);
    this.ws.send(binary ? data : JSON.stringify(data));
    return true;
  }

  close() {
    this.closed = true;
    if (this.ws) this.ws.close();
  }
}

/**
 * Where the picture actually sits inside its box.
 * `object-fit: contain` letterboxes, so overlay maths has to account for the
 * bars or every box is drawn in the wrong place on a non-matching aspect.
 */
export function contentRect(width, height, naturalW, naturalH) {
  if (!naturalW || !naturalH) return { x: 0, y: 0, w: width, h: height, scale: 1 };
  const scale = Math.min(width / naturalW, height / naturalH);
  const w = naturalW * scale;
  const h = naturalH * scale;
  return { x: (width - w) / 2, y: (height - h) / 2, w, h, scale };
}

export function debounce(fn, wait = 250) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

export function relativeTime(iso) {
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return '';
  const delta = (Date.now() - then) / 1000;
  if (delta < 60) return `${Math.max(0, Math.round(delta))}s ago`;
  if (delta < 3600) return `${Math.round(delta / 60)}m ago`;
  if (delta < 86400) return `${Math.round(delta / 3600)}h ago`;
  return new Date(then).toLocaleDateString();
}
