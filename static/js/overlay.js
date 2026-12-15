// Overlay renderer.
//
// The detector produces 3-6 results a second. Drawing those directly gives a
// box that jumps, which reads as "broken" even when the detection is perfect.
// So the overlay runs its own animation loop at display rate and moves each box
// towards where the tracker says the target is going, using the velocity that
// comes with every track. Between detections the box glides; when a new
// detection lands it eases onto it rather than snapping.

import { clamp, contentRect, lerp } from './util.js';

const COLOURS = {
  confirmed: '#35e2a5',
  tentative: '#ffb454',
  lost: '#64748b',
  zoom: '#a78bfa',
  alert: '#ff5c72',
};

export class Overlay {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.sourceW = 0;
    this.sourceH = 0;
    this.boxes = new Map();      // id -> render state
    this.zoom = null;            // { rect, label, gain, at }
    this.focus = null;           // id the operator clicked
    this.showLabels = true;
    this.showTrails = true;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this._raf = null;
    this._resize = this._resize.bind(this);
    this._tick = this._tick.bind(this);
    window.addEventListener('resize', this._resize);
    this._resize();
  }

  setSource(width, height) {
    if (width > 0 && height > 0) {
      this.sourceW = width;
      this.sourceH = height;
    }
  }

  start() {
    if (!this._raf) this._raf = requestAnimationFrame(this._tick);
  }

  stop() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
  }

  clear() {
    this.boxes.clear();
    this.zoom = null;
    const { ctx, canvas } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  /** New detection result: retarget every box, retire the ones that vanished. */
  update(tracks, sourceW, sourceH) {
    this.setSource(sourceW, sourceH);
    const now = performance.now();
    const seen = new Set();

    for (const track of tracks || []) {
      seen.add(track.id);
      const [x1, y1, x2, y2] = track.box;
      const existing = this.boxes.get(track.id);
      if (existing) {
        existing.target = [x1, y1, x2, y2];
        existing.velocity = track.vel || [0, 0];
        existing.at = now;
        existing.track = track;
        existing.gone = 0;
      } else {
        this.boxes.set(track.id, {
          current: [x1, y1, x2, y2],
          target: [x1, y1, x2, y2],
          velocity: track.vel || [0, 0],
          at: now,
          born: now,
          track,
          gone: 0,
          trail: [],
        });
      }
    }

    for (const [id, box] of this.boxes) {
      if (!seen.has(id) && !box.gone) box.gone = now;
    }
  }

  setZoom(zoom) {
    if (!zoom || !zoom.rect) return;
    this.zoom = { ...zoom, at: performance.now() };
  }

  _resize() {
    const { canvas } = this;
    const rect = canvas.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(rect.width * this.dpr));
    canvas.height = Math.max(1, Math.round(rect.height * this.dpr));
    this.cssW = rect.width;
    this.cssH = rect.height;
  }

  _tick(now) {
    this._raf = requestAnimationFrame(this._tick);
    const { ctx, canvas } = this;
    if (canvas.width !== Math.round(this.cssW * this.dpr)) this._resize();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    if (!this.sourceW || !this.sourceH) return;

    const view = contentRect(this.cssW, this.cssH, this.sourceW, this.sourceH);
    this._view = view;
    const toScreen = ([x1, y1, x2, y2]) => [
      view.x + x1 * view.scale,
      view.y + y1 * view.scale,
      view.x + x2 * view.scale,
      view.y + y2 * view.scale,
    ];

    if (this.zoom) this._drawZoom(ctx, toScreen, now);

    for (const [id, box] of [...this.boxes]) {
      if (box.gone && now - box.gone > 700) {
        this.boxes.delete(id);
        continue;
      }
      this._advance(box, now);
      const fade = box.gone ? 1 - (now - box.gone) / 700 : Math.min(1, (now - box.born) / 180);
      this._drawTrack(ctx, toScreen(box.current), box.track, clamp(fade, 0, 1), view.scale, now, box);
    }
  }

  /** Move a box towards where the target should be right now. */
  _advance(box, now) {
    const dt = (now - box.at) / 1000;
    // Extrapolate along the tracker's velocity, but only for a short while -
    // guessing further than a third of a second looks worse than standing still.
    const reach = clamp(dt, 0, 0.35);
    const [vx, vy] = box.velocity || [0, 0];
    const predicted = [
      box.target[0] + vx * reach,
      box.target[1] + vy * reach,
      box.target[2] + vx * reach,
      box.target[3] + vy * reach,
    ];
    const ease = 0.22;
    for (let i = 0; i < 4; i += 1) {
      box.current[i] = lerp(box.current[i], predicted[i], ease);
    }
    if (this.showTrails) {
      const cx = (box.current[0] + box.current[2]) / 2;
      const cy = (box.current[1] + box.current[3]) / 2;
      const last = box.trail[box.trail.length - 1];
      if (!last || Math.hypot(cx - last[0], cy - last[1]) > 3) {
        box.trail.push([cx, cy]);
        if (box.trail.length > 26) box.trail.shift();
      }
    }
  }

  _drawTrack(ctx, screen, track, alpha, scale, now, box) {
    const [x1, y1, x2, y2] = screen;
    const w = x2 - x1;
    const h = y2 - y1;
    const focused = this.focus === track.id;
    let colour = COLOURS[track.state] || COLOURS.tentative;
    if (track.alerted) colour = COLOURS.alert;
    else if (track.zoomed) colour = COLOURS.zoom;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineJoin = 'round';

    if (this.showTrails && box.trail.length > 2) {
      const view = this._view;
      const at = (point) => [view.x + point[0] * view.scale, view.y + point[1] * view.scale];
      ctx.beginPath();
      ctx.moveTo(...at(box.trail[0]));
      for (const point of box.trail.slice(1)) ctx.lineTo(...at(point));
      ctx.strokeStyle = colour;
      ctx.globalAlpha = alpha * 0.22;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.globalAlpha = alpha;
    }

    // Corner brackets read better over moving video than a full rectangle.
    const arm = clamp(Math.min(w, h) * 0.28, 7, 26);
    ctx.strokeStyle = colour;
    ctx.lineWidth = focused ? 2.6 : 1.9;
    ctx.setLineDash(track.state === 'tentative' ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(x1, y1 + arm); ctx.lineTo(x1, y1); ctx.lineTo(x1 + arm, y1);
    ctx.moveTo(x2 - arm, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + arm);
    ctx.moveTo(x2, y2 - arm); ctx.lineTo(x2, y2); ctx.lineTo(x2 - arm, y2);
    ctx.moveTo(x1 + arm, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - arm);
    ctx.stroke();
    ctx.setLineDash([]);

    if (focused || track.alerted) {
      ctx.globalAlpha = alpha * 0.16;
      ctx.fillStyle = colour;
      ctx.fillRect(x1, y1, w, h);
      ctx.globalAlpha = alpha;
    }

    // A ring that breathes on alerted targets, so the eye finds them.
    if (track.alerted) {
      const phase = (now % 1400) / 1400;
      ctx.globalAlpha = alpha * (1 - phase) * 0.55;
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const r = Math.max(w, h) * (0.6 + phase * 0.7);
      ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = alpha;
    }

    if (this.showLabels && w > 26) {
      const conf = Math.round((track.conf || 0) * 100);
      const label = `#${track.id}  ${conf}%`;
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      const textW = ctx.measureText(label).width;
      const badge = track.zoomed ? 20 : 0;
      const bx = x1;
      const by = Math.max(2, y1 - 19);
      ctx.fillStyle = 'rgba(5,8,14,.78)';
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1;
      roundRect(ctx, bx, by, textW + 14 + badge, 17, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = colour;
      ctx.fillText(label, bx + 7, by + 12);
      if (track.zoomed) {
        ctx.fillStyle = COLOURS.zoom;
        ctx.font = '700 9px ui-monospace, Menlo, monospace';
        ctx.fillText('HD', bx + textW + 11, by + 12);
      }
    }
    ctx.restore();
  }

  /** The region the second look is inspecting, with a scan line while fresh. */
  _drawZoom(ctx, toScreen, now) {
    const age = now - this.zoom.at;
    if (age > 2600) { this.zoom = null; return; }
    const alpha = age < 1600 ? 1 : 1 - (age - 1600) / 1000;
    const [x1, y1, x2, y2] = toScreen(this.zoom.rect);

    ctx.save();
    ctx.globalAlpha = clamp(alpha, 0, 1) * 0.9;
    ctx.strokeStyle = COLOURS.zoom;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 5]);
    ctx.lineDashOffset = -(now / 45) % 11;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);

    if (age < 900) {
      const progress = age / 900;
      const y = y1 + (y2 - y1) * progress;
      const gradient = ctx.createLinearGradient(x1, y - 14, x1, y + 14);
      gradient.addColorStop(0, 'rgba(167,139,250,0)');
      gradient.addColorStop(0.5, 'rgba(167,139,250,.5)');
      gradient.addColorStop(1, 'rgba(167,139,250,0)');
      ctx.fillStyle = gradient;
      ctx.fillRect(x1, y - 14, x2 - x1, 28);
    }

    const label = `${this.zoom.label || 'zoom'}${this.zoom.gain ? `  ${this.zoom.gain.toFixed(1)}x` : ''}`;
    ctx.font = '600 10px ui-monospace, Menlo, monospace';
    const textW = ctx.measureText(label).width;
    ctx.fillStyle = 'rgba(5,8,14,.8)';
    roundRect(ctx, x1, Math.max(2, y1 - 16), textW + 12, 14, 4);
    ctx.fill();
    ctx.fillStyle = COLOURS.zoom;
    ctx.fillText(label, x1 + 6, Math.max(2, y1 - 16) + 10.5);
    ctx.restore();
  }

  destroy() {
    this.stop();
    window.removeEventListener('resize', this._resize);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
