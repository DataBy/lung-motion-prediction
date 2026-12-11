// Transport bar + full-sequence timeline: lung volume waveform, temporal split bands, the model's
// 16-frame input window and forecast horizon, the playhead, and a per-frame forecast-error strip.
import type { Dataset } from "../core/dataset";
import { store } from "../core/store";
import { COLORS } from "./theme";
import { icon } from "./icons";

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32];

export class Timeline {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private bg: HTMLCanvasElement | null = null;
  private bgKey = "";
  private w = 0; private h = 0; private dpr = 1;
  private readonly tip: HTMLDivElement;
  private hoverX: number | null = null;
  private readonly timeLabel: HTMLElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly volRange: [number, number];
  private readonly errMax = 8;
  readonly pad = { l: 56, r: 16, top: 18, wave: 58, gap: 8, err: 30 };

  constructor(root: HTMLElement, private readonly ds: Dataset) {
    root.innerHTML = `
      <div class="transport">
        <button class="btn icon-btn" data-act="back" aria-label="Retroceder un cuadro" title="Cuadro anterior (←)">${icon("stepBack")}</button>
        <button class="btn icon-btn primary" data-act="play" aria-label="Reproducir o pausar" title="Reproducir / pausar (espacio)"></button>
        <button class="btn icon-btn" data-act="fwd" aria-label="Avanzar un cuadro" title="Cuadro siguiente (→)">${icon("stepFwd")}</button>
        <label class="field compact"><span>Velocidad</span>
          <select data-act="speed" aria-label="Velocidad de reproducción">${SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join("")}</select>
        </label>
        <div class="field compact"><span>Horizonte IA</span>
          <div class="seg" role="radiogroup" aria-label="Horizonte de predicción">
            ${[1, 2, 3, 4].map((h) => `<button role="radio" data-h="${h}" title="${h} paso(s) = ${(h * ds.dt).toFixed(2)} s">+${(h * ds.dt).toFixed(2)} s</button>`).join("")}
          </div>
        </div>
        <div class="time-readout" aria-live="off"></div>
      </div>
      <div class="timeline-canvas-wrap"><canvas aria-label="Línea de tiempo de la secuencia"></canvas><div class="tl-tip" hidden></div></div>`;
    this.canvas = root.querySelector("canvas")!;
    this.ctx = this.canvas.getContext("2d")!;
    this.tip = root.querySelector(".tl-tip")!;
    this.timeLabel = root.querySelector(".time-readout")!;
    this.playBtn = root.querySelector('[data-act="play"]')!;
    let lo = Infinity, hi = -Infinity;
    for (let t = 0; t < ds.T; t++) { const v = ds.signal(2, t); lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const m = 0.08 * (hi - lo);
    this.volRange = [lo - m, hi + m];

    root.querySelector('[data-act="back"]')!.addEventListener("click", () => this.step(-1));
    root.querySelector('[data-act="fwd"]')!.addEventListener("click", () => this.step(1));
    this.playBtn.addEventListener("click", () => store.set({ playing: !store.s.playing }));
    const speedSel = root.querySelector<HTMLSelectElement>('[data-act="speed"]')!;
    speedSel.value = String(store.s.speed);
    speedSel.addEventListener("change", () => store.set({ speed: Number(speedSel.value) }));
    root.querySelectorAll<HTMLButtonElement>("[data-h]").forEach((b) =>
      b.addEventListener("click", () => store.set({ horizon: Number(b.dataset.h) })));
    store.on(["playing", "horizon", "speed"], () => this.syncControls());
    this.syncControls();

    let wasPlaying = false;
    const scrub = (e: PointerEvent): void => {
      const f = this.xToFrame(e.offsetX);
      store.set({ frame: Math.min(Math.max(f, 0), ds.T - 1) });
    };
    this.canvas.addEventListener("pointerdown", (e) => {
      wasPlaying = store.s.playing;
      store.set({ playing: false });
      this.canvas.setPointerCapture(e.pointerId);
      scrub(e);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      this.hoverX = e.offsetX;
      if (this.canvas.hasPointerCapture(e.pointerId)) scrub(e);
      this.updateTip(e.offsetX);
    });
    this.canvas.addEventListener("pointerup", (e) => {
      if (this.canvas.hasPointerCapture(e.pointerId)) { this.canvas.releasePointerCapture(e.pointerId); store.set({ playing: wasPlaying }); }
    });
    this.canvas.addEventListener("pointerleave", () => { this.hoverX = null; this.tip.hidden = true; });
    new ResizeObserver(() => this.resize()).observe(this.canvas.parentElement!);
    this.resize();
  }

  step(d: number): void {
    store.set({ playing: false, frame: Math.min(Math.max(Math.round(store.s.frame) + d, 0), this.ds.T - 1) });
  }

  private syncControls(): void {
    const s = store.s;
    this.playBtn.innerHTML = icon(s.playing ? "pause" : "play");
    this.playBtn.setAttribute("aria-pressed", String(s.playing));
    this.canvas.closest(".timeline")?.querySelectorAll<HTMLButtonElement>("[data-h]").forEach((b) => {
      b.setAttribute("aria-checked", String(Number(b.dataset.h) === s.horizon));
    });
    this.bgKey = "";
  }

  private resize(): void {
    const wrap = this.canvas.parentElement!;
    this.dpr = Math.min(window.devicePixelRatio, 2);
    this.w = wrap.clientWidth; this.h = wrap.clientHeight;
    this.pad.wave = Math.max(26, this.h - this.pad.top - this.pad.gap - this.pad.err - 20);
    this.canvas.width = Math.round(this.w * this.dpr); this.canvas.height = Math.round(this.h * this.dpr);
    this.canvas.style.width = `${this.w}px`; this.canvas.style.height = `${this.h}px`;
    this.bgKey = "";
  }

  private frameToX(f: number): number { return this.pad.l + (f / (this.ds.T - 1)) * (this.w - this.pad.l - this.pad.r); }
  private xToFrame(x: number): number { return ((x - this.pad.l) / (this.w - this.pad.l - this.pad.r)) * (this.ds.T - 1); }

  private buildBackground(): void {
    const { ds, pad } = this;
    const c = document.createElement("canvas");
    c.width = this.canvas.width; c.height = this.canvas.height;
    const g = c.getContext("2d")!;
    g.scale(this.dpr, this.dpr);
    const y0 = pad.top, y1 = pad.top + pad.wave, e0 = y1 + pad.gap, e1 = e0 + pad.err;
    // Split bands.
    const bands: [string, [number, number][], string][] = [
      ["PRUEBA", ds.meta.assets.split.test, "rgba(51,140,237,0.10)"],
      ["ENTRENAMIENTO", ds.meta.assets.split.train, "rgba(255,255,255,0.035)"],
      ["VALIDACIÓN", ds.meta.assets.split.val, "rgba(210,142,5,0.08)"],
    ];
    g.font = "600 9.5px Inter Variable, system-ui, sans-serif";
    g.textBaseline = "top";
    for (const [label, segs, col] of bands) for (const [a, b] of segs) {
      const xa = this.frameToX(a), xb = this.frameToX(b - 1);
      g.fillStyle = col;
      g.fillRect(xa, y0 - 14, xb - xa, e1 - y0 + 14);
      g.fillStyle = COLORS.text2;
      g.fillText(label, xa + 4, y0 - 13);
    }
    // Volume waveform (min/max per pixel column).
    const yv = (v: number): number => y1 - ((v - this.volRange[0]) / (this.volRange[1] - this.volRange[0])) * pad.wave;
    g.strokeStyle = COLORS.observed;
    g.lineWidth = 1;
    g.beginPath();
    const cols = Math.max(1, Math.floor(this.w - pad.l - pad.r));
    for (let px = 0; px <= cols; px++) {
      const f0 = Math.floor((px / cols) * (ds.T - 1)), f1 = Math.max(f0 + 1, Math.floor(((px + 1) / cols) * (ds.T - 1)));
      let lo = Infinity, hi = -Infinity;
      for (let f = f0; f <= Math.min(f1, ds.T - 1); f++) { const v = ds.signal(2, f); lo = Math.min(lo, v); hi = Math.max(hi, v); }
      g.moveTo(pad.l + px + 0.5, yv(hi)); g.lineTo(pad.l + px + 0.5, yv(lo) + 0.6);
    }
    g.stroke();
    // Error strip: model vs persistence at the selected horizon (mm RMSE).
    const h = store.s.horizon;
    const ye = (v: number): number => e1 - (Math.min(v, this.errMax) / this.errMax) * pad.err;
    g.strokeStyle = COLORS.grid; g.lineWidth = 1;
    g.beginPath(); g.moveTo(pad.l, e1 + 0.5); g.lineTo(this.w - pad.r, e1 + 0.5); g.stroke();
    for (const [model, col] of [[1, COLORS.persistence], [0, COLORS.ai]] as const) {
      g.strokeStyle = col; g.lineWidth = model === 0 ? 1.4 : 1;
      g.globalAlpha = model === 0 ? 1 : 0.75;
      g.beginPath();
      let started = false;
      for (let px = 0; px <= cols; px++) {
        const f0 = Math.floor((px / cols) * (ds.T - 1)), f1 = Math.max(f0 + 1, Math.floor(((px + 1) / cols) * (ds.T - 1)));
        let s = 0, n = 0;
        for (let f = f0; f < Math.min(f1, ds.T); f++) { const v = ds.error(f, h, model); if (Number.isFinite(v)) { s += v; n++; } }
        if (!n) { started = false; continue; }
        const y = ye(s / n);
        if (!started) { g.moveTo(pad.l + px, y); started = true; } else g.lineTo(pad.l + px, y);
      }
      g.stroke();
    }
    g.globalAlpha = 1;
    // Axis labels (secondary ink).
    g.fillStyle = COLORS.text2;
    g.font = "500 10px Inter Variable, system-ui, sans-serif";
    g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText("Vol. (ml)", pad.l - 8, (y0 + y1) / 2 - 7);
    g.fillText(`${Math.round(this.volRange[0])}–${Math.round(this.volRange[1])}`, pad.l - 8, (y0 + y1) / 2 + 7);
    g.fillText("RMSE", pad.l - 8, (e0 + e1) / 2 - 6);
    g.fillText(`0–${this.errMax} mm`, pad.l - 8, (e0 + e1) / 2 + 7);
    // Minute ticks.
    g.textAlign = "center"; g.textBaseline = "top";
    for (let m = 0; m * 60 <= ds.duration; m++) {
      const x = this.frameToX((m * 60) / ds.dt);
      g.fillStyle = COLORS.axis; g.fillRect(x, e1 + 2, 1, 4);
      g.fillStyle = COLORS.text2; g.fillText(`${m}:00`, x, e1 + 7);
    }
    this.bg = c;
  }

  private updateTip(x: number): void {
    const { ds } = this;
    const f = Math.round(this.xToFrame(x));
    if (f < 0 || f >= ds.T) { this.tip.hidden = true; return; }
    const h = store.s.horizon;
    const ai = ds.error(f, h, 0), pe = ds.error(f, h, 1);
    const fmt = (v: number): string => (Number.isFinite(v) ? `${v.toFixed(2)} mm` : "—");
    this.tip.innerHTML = `<b>${(f * ds.dt).toFixed(1)} s</b> · cuadro ${f}<br>Volumen izq.: ${ds.signal(2, f).toFixed(0)} ml<br>
      <i class="sw" style="background:${COLORS.ai}"></i>RMSE IA (+${(h * ds.dt).toFixed(2)} s): ${fmt(ai)}<br>
      <i class="sw" style="background:${COLORS.persistence}"></i>RMSE persistencia: ${fmt(pe)}`;
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth;
    this.tip.style.left = `${Math.min(Math.max(x - tw / 2, 4), this.w - tw - 4)}px`;
  }

  draw(): void {
    const { ds, pad, ctx } = this;
    const key = `${this.w}x${this.h}|${store.s.horizon}`;
    if (key !== this.bgKey || !this.bg) { this.buildBackground(); this.bgKey = key; }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.drawImage(this.bg!, 0, 0);
    ctx.scale(this.dpr, this.dpr);
    const f = store.s.frame, h = store.s.horizon;
    const y0 = pad.top - 14, y1 = pad.top + pad.wave + pad.gap + pad.err;
    // Model input window (16 frames) and forecast horizon.
    const xi0 = this.frameToX(Math.max(0, f - ds.Tin + 1)), xi1 = this.frameToX(f);
    const xf1 = this.frameToX(Math.min(ds.T - 1, f + h));
    ctx.fillStyle = "rgba(232,235,239,0.10)";
    ctx.fillRect(xi0, y0, Math.max(1.5, xi1 - xi0), y1 - y0);
    ctx.fillStyle = COLORS.alpha(COLORS.ai, 0.28);
    ctx.fillRect(xi1, y0, Math.max(1.5, xf1 - xi1), y1 - y0);
    // Playhead.
    ctx.fillStyle = COLORS.observed;
    ctx.fillRect(Math.round(xi1) - 1, y0 - 2, 2, y1 - y0 + 4);
    ctx.beginPath(); ctx.arc(xi1, y0 - 2, 4, 0, Math.PI * 2); ctx.fill();
    if (this.hoverX !== null) {
      ctx.fillStyle = "rgba(232,235,239,0.35)";
      ctx.fillRect(Math.round(this.hoverX), y0, 1, y1 - y0);
    }
    const t = f * ds.dt;
    const mm = Math.floor(t / 60), ss = t - mm * 60;
    this.timeLabel.innerHTML = `<b>${mm}:${ss.toFixed(1).padStart(4, "0")}</b> / ${Math.floor(ds.duration / 60)}:${(ds.duration % 60).toFixed(0).padStart(2, "0")} · cuadro <b>${Math.floor(f)}</b> / ${ds.T - 1}`;
  }
}
