// The two video sources.
//
// Both present the same interface to the console: start/stop, a media element
// to put on the stage, a size for the overlay to map against, and events for
// results, alerts and state changes.

import { Socket, api, clamp } from './util.js';

class Source extends EventTarget {
  constructor(name) {
    super();
    this.name = name;
    this.running = false;
    this.socket = null;
    this.lastResult = null;
  }

  emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }

  handleMessage(payload) {
    if (payload.type === 'alert' || payload.alert) {
      this.emit('alert', payload.payload || payload);
      return;
    }
    if (payload.type === 'hello') { this.emit('hello', payload); return; }
    if (payload.type === 'detections') {
      this.lastResult = payload;
      this.emit('result', payload);
      if (payload.zoom) this.emit('zoom', payload.zoom);
    }
  }

  naturalSize() { return [0, 0]; }
  dispose() { if (this.socket) this.socket.close(); }
}

// ---------------------------------------------------------------- phone ---
export class PhoneSource extends Source {
  constructor(img) {
    super('phone');
    this.img = img;
    this.serial = '';
  }

  connect() {
    this.socket = new Socket('/ws/phone');
    this.socket.addEventListener('json', (event) => this.handleMessage(event.detail));
    this.socket.addEventListener('open', () => this.emit('link', { up: true }));
    this.socket.addEventListener('close', () => this.emit('link', { up: false }));
    this.socket.connect();
  }

  handleMessage(payload) {
    if (payload.type === 'hello') {
      this.running = !!payload.running;
      this.emit('state', { running: this.running, status: payload.status });
      if (this.running) this.attachFeed();
      return;
    }
    if (payload.type === 'state') {
      this.running = !!payload.running;
      this.emit('state', { running: this.running });
      return;
    }
    super.handleMessage(payload);
  }

  attachFeed() {
    // The cache-buster matters: without it a reconnect can reuse the dead
    // multipart response and the picture never comes back.
    this.img.src = `/api/phone/preview?t=${Date.now()}`;
  }

  detachFeed() {
    this.img.removeAttribute('src');
  }

  async start(options = {}) {
    const result = await api('/api/phone/start', { method: 'POST', body: { serial: options.serial || '' } });
    if (result.started) {
      this.running = true;
      this.serial = result.serial || options.serial || '';
      this.attachFeed();
      this.emit('state', { running: true, status: result });
    } else {
      this.emit('state', { running: false, error: result.reason || 'could not start', checks: result.checks });
    }
    return result;
  }

  async stop() {
    this.running = false;
    this.detachFeed();
    const result = await api('/api/phone/stop', { method: 'POST' });
    this.emit('state', { running: false });
    return result;
  }

  naturalSize() {
    const result = this.lastResult;
    if (result && result.frame_w) return [result.frame_w, result.frame_h];
    return [this.img.naturalWidth, this.img.naturalHeight];
  }

  /** Draw a region of the live preview into the zoom inset. */
  drawInset(canvas, rect) {
    const [sw, sh] = this.naturalSize();
    if (!this.img.naturalWidth || !sw) return false;
    const kx = this.img.naturalWidth / sw;
    const ky = this.img.naturalHeight / sh;
    const [x1, y1, x2, y2] = rect;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    try {
      ctx.drawImage(
        this.img,
        x1 * kx, y1 * ky, Math.max(1, (x2 - x1) * kx), Math.max(1, (y2 - y1) * ky),
        0, 0, canvas.width, canvas.height,
      );
      return true;
    } catch { return false; }
  }
}

// --------------------------------------------------------------- webcam ---
export class WebcamSource extends Source {
  constructor(video) {
    super('webcam');
    this.video = video;
    this.stream = null;
    this.deviceId = '';
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: false });
    this.zoomCanvas = document.createElement('canvas');
    this.zoomCtx = this.zoomCanvas.getContext('2d');
    this.sendWidth = 512;
    this.quality = 0.62;
    this.maxFps = 15;
    this.inFlight = false;
    this.lastSend = 0;
    this.pendingZoom = null;
    this.lastZoomRect = null;
    this.sent = 0;
    this.uploaded = 0;
  }

  async listCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === 'videoinput');
    } catch { return []; }
  }

  async start(options = {}) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('This browser cannot open a camera. Chrome, Edge, Firefox and Safari all can.');
    }
    this.deviceId = options.deviceId || this.deviceId;
    // Ask for the best the camera has: the zoom pass crops from these pixels,
    // so resolution here is what buys the extra detail later.
    const constraints = {
      audio: false,
      video: {
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 30 },
        ...(this.deviceId ? { deviceId: { exact: this.deviceId } } : {}),
      },
    };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (error) {
      if (error.name === 'OverconstrainedError') {
        this.stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw new Error(
          error.name === 'NotAllowedError'
            ? 'Camera permission was refused - allow it in the browser address bar and try again.'
            : `Could not open the camera: ${error.message || error.name}`,
        );
      }
    }
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
    await new Promise((resolve) => {
      if (this.video.videoWidth) return resolve();
      this.video.addEventListener('loadedmetadata', resolve, { once: true });
    });

    this.running = true;
    if (!this.socket) {
      this.socket = new Socket('/ws/webcam');
      this.socket.addEventListener('json', (event) => this.onReply(event.detail));
      this.socket.addEventListener('open', () => { this.inFlight = false; this.emit('link', { up: true }); this.pump(); });
      this.socket.addEventListener('close', () => { this.inFlight = false; this.emit('link', { up: false }); });
      this.socket.connect();
    }
    const track = this.stream.getVideoTracks()[0];
    this.emit('state', {
      running: true,
      label: track ? track.label : '',
      settings: track ? track.getSettings() : {},
    });
    this.pump();
    return { started: true };
  }

  async stop() {
    this.running = false;
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    this.video.srcObject = null;
    this.inFlight = false;
    this.emit('state', { running: false });
  }

  naturalSize() { return [this.video.videoWidth, this.video.videoHeight]; }

  onReply(payload) {
    if (payload.type === 'wait') {
      this.inFlight = false;
      setTimeout(() => this.pump(), 700);
      return;
    }
    if (payload.type === 'skip') {
      this.inFlight = false;
      setTimeout(() => this.pump(), 40);
      return;
    }
    if (payload.type === 'detections') {
      // Send frames the detector can use: roughly twice the size it actually
      // runs at. Bigger is wasted upload and encode time on a slow laptop.
      const imgsz = (payload.stats && payload.stats.imgsz) || 256;
      this.sendWidth = clamp(Math.round(imgsz * 2 / 16) * 16, 320, 960);
      this.inFlight = false;
      if (payload.zoom_request) this.pendingZoom = payload.zoom_request;
      this.handleMessage(payload);
      this.pump();
      return;
    }
    this.handleMessage(payload);
  }

  pump() {
    if (!this.running || document.hidden) return;
    if (this.inFlight) {
      // Pacing is by acknowledgement, so one lost reply would otherwise stall
      // the camera for good. Give it a few seconds, then carry on.
      if (performance.now() - this.lastSend > 4000) {
        this.inFlight = false;
      } else {
        clearTimeout(this._watchdog);
        this._watchdog = setTimeout(() => this.pump(), 4200);
        return;
      }
    }
    if (!this.socket || !this.socket.open) return;
    if (!this.video.videoWidth) return;

    if (this.pendingZoom) {
      const request = this.pendingZoom;
      this.pendingZoom = null;
      this.sendZoom(request);
      return;
    }
    const now = performance.now();
    const gap = 1000 / this.maxFps;
    if (now - this.lastSend < gap) {
      setTimeout(() => this.pump(), gap - (now - this.lastSend));
      return;
    }
    this.lastSend = now;
    this.sendFrame();
  }

  /** Both send paths mark the moment the socket was last given something. */
  _sending() {
    this.inFlight = true;
    this.lastSend = performance.now();
  }

  sendFrame() {
    const { video } = this;
    const width = Math.min(this.sendWidth, video.videoWidth);
    const height = Math.round(width * video.videoHeight / video.videoWidth);
    if (this.canvas.width !== width) { this.canvas.width = width; this.canvas.height = height; }
    this.ctx.drawImage(video, 0, 0, width, height);
    this._sending();
    this.canvas.toBlob((blob) => {
      if (!blob || !this.socket || !this.socket.open) { this.inFlight = false; return; }
      this.sent += 1;
      this.uploaded += blob.size;
      this.socket.send(pack({ type: 'frame', w: width, h: height, fw: video.videoWidth, fh: video.videoHeight }, blob));
    }, 'image/jpeg', this.quality);
  }

  /**
   * The point of the whole exercise: crop the requested region straight out of
   * the full-resolution camera frame, at high JPEG quality, and send only that.
   */
  sendZoom(request) {
    const { video } = this;
    const [x1, y1, x2, y2] = request.rect;
    const sw = Math.max(8, Math.round(x2 - x1));
    const sh = Math.max(8, Math.round(y2 - y1));
    const out = Math.min(640, Math.max(sw, sh));
    this.zoomCanvas.width = out;
    this.zoomCanvas.height = Math.round(out * sh / sw);
    this.zoomCtx.imageSmoothingQuality = 'high';
    this.zoomCtx.drawImage(video, x1, y1, sw, sh, 0, 0, this.zoomCanvas.width, this.zoomCanvas.height);
    this.lastZoomRect = request.rect;
    this._sending();
    this.emit('zoom', { ...request, at: Date.now() });
    this.zoomCanvas.toBlob((blob) => {
      if (!blob || !this.socket || !this.socket.open) { this.inFlight = false; return; }
      this.uploaded += blob.size;
      this.socket.send(pack({ type: 'zoom', seq: request.seq }, blob));
    }, 'image/jpeg', 0.92);
  }

  drawInset(canvas, rect) {
    if (!this.video.videoWidth) return false;
    const [x1, y1, x2, y2] = rect;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    try {
      ctx.drawImage(this.video, x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1),
        0, 0, canvas.width, canvas.height);
      return true;
    } catch { return false; }
  }

  stats() {
    return { sent: this.sent, uploaded: this.uploaded, sendWidth: this.sendWidth };
  }
}

/** [uint32 header length][JSON header][JPEG] - see ws_webcam in api.py. */
function pack(header, blob) {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, json.length, false);
  return new Blob([prefix, json, blob]);
}
