// boxes.js - detection boxes that glide and fade instead of jumping and blinking.
//
// The server sends a fresh box list a few times a second. Each box carries the
// id of the drone it belongs to (track.py), so a box can be followed from one
// list to the next: it glides to its new position over the time until the next
// list is due, fades in when it appears and fades out when it goes. Boxes the
// server is holding over a missed detection are drawn fainter.
//
// The canvas is a layer over the picture with the same pixel size and the same
// CSS object-fit, so boxes line up with the drone however the picture is
// scaled or cropped on screen.
//
// Cost: a few rectangles, redrawn at most 30 times a second, and only while
// something is moving or fading - the loop stops when everything has settled.

class BoxLayer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.items = new Map();     // id -> {from, to, t0, dur, conf, held, born, gone}
    this.srcW = 0; this.srcH = 0;
    this.lastUpdate = 0;
    this.gap = 150;             // ms between box lists, measured as they arrive
    this.raf = 0;
    this.lastDraw = 0;
  }

  // The size, in pixels, of the picture underneath.
  resize(w, h) {
    if (!w || !h || (this.canvas.width === w && this.canvas.height === h)) return;
    this.canvas.width = w; this.canvas.height = h;
    this.kick();
  }

  update(list, srcW, srcH) {
    const now = performance.now();
    if (this.lastUpdate) {
      const gap = now - this.lastUpdate;
      this.gap = Math.min(600, Math.max(60, 0.7 * this.gap + 0.3 * gap));
    }
    this.lastUpdate = now;
    if (srcW !== this.srcW || srcH !== this.srcH) {   // rotated: start over
      this.items.clear(); this.srcW = srcW; this.srcH = srcH;
    }
    const seen = new Set();
    for (const b of list || []) {
      const id = b.length > 6 ? b[6] : `${b[0]},${b[1]}`;
      seen.add(id);
      const to = [b[0], b[1], b[2], b[3]];
      const it = this.items.get(id);
      if (it && !it.gone) {
        // glide from wherever it is drawn now, arriving as the next list does
        Object.assign(it, { from: this.at(it, now), to, t0: now, dur: this.gap,
                            conf: b[5], held: !!b[7] });
      } else {
        this.items.set(id, { from: to, to, t0: now, dur: 1, conf: b[5],
                             held: !!b[7], born: now, gone: 0 });
      }
    }
    // gone from the list: fade out where it was
    for (const [id, it] of this.items) {
      if (!seen.has(id) && !it.gone) { it.from = it.to = this.at(it, now); it.gone = now; }
    }
    this.kick();
  }

  clear() {
    this.items.clear();
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  at(it, now) {
    const k = Math.min(1, Math.max(0, (now - it.t0) / it.dur));
    return it.from.map((v, i) => v + (it.to[i] - v) * k);
  }

  kick() {
    if (!this.raf) this.raf = requestAnimationFrame((t) => this.frame(t));
  }

  frame(now) {
    this.raf = 0;
    if (now - this.lastDraw < 30) { this.kick(); return; }   // ~30 fps is plenty
    this.lastDraw = now;
    if (this.draw(performance.now())) this.kick();
  }

  // Returns true while anything is still moving or fading.
  draw(now) {
    const { ctx, canvas } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!this.srcW || !this.items.size) return false;
    const sx = canvas.width / this.srcW, sy = canvas.height / this.srcH;
    const lw = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 300));
    const fs = Math.max(14, Math.round(canvas.width / 55));
    ctx.lineWidth = lw;
    ctx.font = `bold ${fs}px Arial`;
    ctx.strokeStyle = ctx.fillStyle = 'lime';
    let busy = false;
    for (const [id, it] of this.items) {
      let alpha = it.held ? 0.5 : 1;
      if (it.gone) {
        const f = (now - it.gone) / 250;
        if (f >= 1) { this.items.delete(id); continue; }
        alpha *= 1 - f; busy = true;
      } else {
        const fin = Math.min(1, (now - it.born) / 150);
        alpha *= fin;
        if (fin < 1 || now - it.t0 < it.dur) busy = true;
      }
      const [x1, y1, x2, y2] = this.at(it, now);
      ctx.globalAlpha = alpha;
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      ctx.fillText(`drone ${(it.conf * 100).toFixed(0)}%`, x1 * sx + 2, Math.max(fs, y1 * sy - 6));
    }
    ctx.globalAlpha = 1;
    return busy;
  }
}
