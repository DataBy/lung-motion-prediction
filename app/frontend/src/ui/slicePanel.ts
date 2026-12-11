// 2D slice view: how the cross-section and the coordinates of points on it change as the lung moves.
import type { Dataset } from "../core/dataset";
import type { Engine, FrameState } from "../core/engine";
import { store, type Orientation } from "../core/store";
import { makePlane, toPlane, fromPlane } from "../geometry/slicer";
import { COLORS } from "./theme";
import { icon } from "./icons";

const AXES: Record<Orientation, [string, string]> = {
  axial: ["x", "y"], coronal: ["x", "z"], sagittal: ["y", "z"], oblique: ["u", "v"],
};
const ORIENT_LABEL: Record<Orientation, string> = { axial: "Axial", coronal: "Coronal", sagittal: "Sagital", oblique: "Oblicuo" };

export class SlicePanel {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly chips: HTMLElement;
  private readonly readout: HTMLElement;
  private readonly offsetInput: HTMLInputElement;
  private readonly offsetLabel: HTMLElement;
  private w = 0; private h = 0; private dpr = 1;
  private scale = 1; private cu = 0; private cv = 0;
  private fitKey = "";
  private hover: [number, number] | null = null;

  constructor(root: HTMLElement, private readonly ds: Dataset, private readonly engine: Engine) {
    root.innerHTML = `
      <header class="panel-head">
        <div class="panel-title">${icon("plane", 16)}<span>Corte</span></div>
        <div class="head-right">
          <div class="seg small" role="radiogroup" aria-label="Orientación del corte">
            ${(Object.keys(ORIENT_LABEL) as Orientation[]).map((o) => `<button role="radio" data-orient="${o}">${ORIENT_LABEL[o]}</button>`).join("")}
          </div>
          <button class="btn icon-btn ghost" data-act="expand" aria-pressed="false" aria-label="Ampliar la vista del corte" title="Ampliar la vista del corte">${icon("maximize", 16)}</button>
        </div>
      </header>
      <div class="slice-controls">
        <label class="field grow"><span class="offset-label">Posición</span>
          <input type="range" class="offset" min="-150" max="150" step="0.5" aria-label="Posición del plano a lo largo de su normal"/>
        </label>
        <div class="seg small" role="radiogroup" aria-label="Tipo de corte">
          <button role="radio" data-mode="fixed" title="Plano fijo en el espacio, como un corte de RM/TC: el pulmón se mueve a través de él">Plano fijo</button>
          <button role="radio" data-mode="material" title="Corte material: los puntos de tejido que estaban en el plano en la forma media se siguen en el tiempo (flechas = desplazamiento)">Material</button>
        </div>
        <div class="tilts" hidden>
          <label class="field"><span>Inclinación α</span><input type="range" class="tiltA" min="-60" max="60" step="1"/></label>
          <label class="field"><span>Inclinación β</span><input type="range" class="tiltB" min="-60" max="60" step="1"/></label>
        </div>
      </div>
      <div class="slice-body">
        <div class="slice-canvas-wrap">
          <canvas aria-label="Vista del corte 2D. Clic para colocar el punto objetivo; rueda para mover el plano."></canvas>
          <div class="slice-readout mono"></div>
        </div>
        <div class="slice-aside">
          <div class="chips"></div>
          <div class="slice-legend">
            <span title="Contorno real (4D-RM) ahora"><i class="ln" style="border-color:${COLORS.observed}"></i>Real</span>
            <span title="Contorno predicho por la IA para t + h"><i class="ln dash" style="border-color:${COLORS.ai}"></i>IA t+h</span>
            <span title="Contorno real en t + h (lo que la IA intenta predecir)"><i class="ln dot-line" style="border-color:${COLORS.observed}"></i>Real t+h</span>
            <span class="opt" title="Corte de la forma media μ del modelo PCA"><i class="ln dash" style="border-color:${COLORS.reference}"></i>Media μ</span>
            <span class="opt" title="Pulmón derecho (solo datos)"><i class="ln" style="border-color:${COLORS.contralateral}"></i>Pulm. der.</span>
            <span title="Punto objetivo"><i class="dot" style="background:${COLORS.target}"></i>Objetivo</span>
            <span class="mat" title="Flecha: desplazamiento del tejido desde su posición en la forma media μ"><i class="ln" style="border-color:${COLORS.observed}"></i>→ desde μ</span>
            <span class="mat" title="Componente del desplazamiento fuera del plano (escala ±12 mm)"><i class="dot" style="background:${COLORS.diverge(0)}"></i>w ≈ 0</span>
            <span class="mat" title="Componente del desplazamiento fuera del plano (escala ±12 mm)"><i class="dot" style="background:${COLORS.diverge(-1)}"></i>w &lt; 0</span>
            <span class="mat" title="Componente del desplazamiento fuera del plano (escala ±12 mm)"><i class="dot" style="background:${COLORS.diverge(1)}"></i>w &gt; 0</span>
          </div>
        </div>
      </div>`;
    this.canvas = root.querySelector("canvas")!;
    this.ctx = this.canvas.getContext("2d")!;
    this.chips = root.querySelector(".chips")!;
    this.readout = root.querySelector(".slice-readout")!;
    this.offsetInput = root.querySelector(".offset")!;
    this.offsetLabel = root.querySelector(".offset-label")!;

    root.querySelectorAll<HTMLButtonElement>("[data-orient]").forEach((b) => b.addEventListener("click", () => {
      store.set({ orient: b.dataset.orient as Orientation, offset: 0 });
    }));
    root.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((b) => b.addEventListener("click", () => {
      store.set({ sliceMode: b.dataset.mode as "fixed" | "material" });
    }));
    this.offsetInput.addEventListener("input", () => store.set({ offset: Number(this.offsetInput.value) }));
    const expand = root.querySelector<HTMLButtonElement>('[data-act="expand"]')!;
    expand.addEventListener("click", () => {
      const on = root.classList.toggle("expanded");
      expand.setAttribute("aria-pressed", String(on));
      expand.innerHTML = icon(on ? "minimize" : "maximize", 16);
      expand.title = on ? "Reducir la vista del corte" : "Ampliar la vista del corte";
    });
    const tA = root.querySelector<HTMLInputElement>(".tiltA")!, tB = root.querySelector<HTMLInputElement>(".tiltB")!;
    tA.addEventListener("input", () => store.set({ tiltA: Number(tA.value) }));
    tB.addEventListener("input", () => store.set({ tiltB: Number(tB.value) }));
    store.on(["orient", "sliceMode", "offset", "tiltA", "tiltB"], () => this.syncControls(root));
    this.syncControls(root);

    const toUV = (e: PointerEvent | MouseEvent): [number, number] =>
      [(e.offsetX - this.w / 2) / this.scale + this.cu, -(e.offsetY - this.h / 2) / this.scale + this.cv];
    this.canvas.addEventListener("pointermove", (e) => { this.hover = toUV(e); });
    this.canvas.addEventListener("pointerleave", () => { this.hover = null; });
    this.canvas.addEventListener("click", (e) => {
      const [u, v] = toUV(e);
      this.engine.placeTargetAtCurrent(fromPlane(this.engine.fs.plane, u, v));
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [lo, hi] = this.engine.offsetRange();
      store.set({ offset: Math.min(hi, Math.max(lo, store.s.offset - Math.sign(e.deltaY) * 2)) });
    }, { passive: false });
    new ResizeObserver(() => this.resize()).observe(this.canvas.parentElement!);
    this.resize();
  }

  private syncControls(root: HTMLElement): void {
    const s = store.s;
    root.querySelectorAll<HTMLButtonElement>("[data-orient]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.orient === s.orient)));
    root.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === s.sliceMode)));
    (root.querySelector(".tilts") as HTMLElement).hidden = s.orient !== "oblique";
    root.dataset.mode = s.sliceMode;
    const [lo, hi] = this.engine.offsetRange();
    this.offsetInput.min = String(lo); this.offsetInput.max = String(hi);
    if (document.activeElement !== this.offsetInput) this.offsetInput.value = String(s.offset);
    root.querySelector<HTMLInputElement>(".tiltA")!.value = String(s.tiltA);
    root.querySelector<HTMLInputElement>(".tiltB")!.value = String(s.tiltB);
  }

  private resize(): void {
    const wrap = this.canvas.parentElement!;
    this.dpr = Math.min(window.devicePixelRatio, 2);
    this.w = wrap.clientWidth; this.h = wrap.clientHeight;
    this.canvas.width = Math.round(this.w * this.dpr); this.canvas.height = Math.round(this.h * this.dpr);
    this.canvas.style.width = `${this.w}px`; this.canvas.style.height = `${this.h}px`;
    this.fitKey = "";
  }

  /** Stable framing: fit both lungs' reference vertices projected on the plane basis (offset-independent). */
  private fit(): void {
    const s = store.s, ds = this.ds;
    const key = `${s.orient}|${s.tiltA}|${s.tiltB}|${this.w}x${this.h}`;
    if (key === this.fitKey) return;
    this.fitKey = key;
    const p = makePlane(s.orient, ds.center, 0, s.tiltA, s.tiltB);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const arr of [ds.refLeft, ds.refRight]) for (let i = 0; i < arr.length; i += 3) {
      const [u, v] = toPlane(p, arr[i], arr[i + 1], arr[i + 2]);
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const m = 22;
    this.scale = Math.min((this.w - 2 * m) / (u1 - u0 + 30), (this.h - 2 * m) / (v1 - v0 + 30));
    this.cu = (u0 + u1) / 2; this.cv = (v0 + v1) / 2;
  }

  private X(u: number): number { return this.w / 2 + (u - this.cu) * this.scale; }
  private Y(v: number): number { return this.h / 2 - (v - this.cv) * this.scale; }

  private path(loops: Float32Array[]): Path2D {
    const p = new Path2D();
    for (const L of loops) {
      for (let i = 0; i < L.length; i += 2) {
        if (i === 0) p.moveTo(this.X(L[i]), this.Y(L[i + 1])); else p.lineTo(this.X(L[i]), this.Y(L[i + 1]));
      }
      p.closePath();
    }
    return p;
  }

  draw(fs: FrameState): void {
    this.fit();
    const { ctx, ds } = this;
    const s = store.s;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = COLORS.surface;
    ctx.fillRect(0, 0, this.w, this.h);

    // Grid: major lines labelled every `major` mm (chosen so labels never collide), minor every major/5.
    const uA = this.cu - this.w / 2 / this.scale, uB = this.cu + this.w / 2 / this.scale;
    const vA = this.cv - this.h / 2 / this.scale, vB = this.cv + this.h / 2 / this.scale;
    const major = [10, 20, 25, 50, 100, 200, 500].find((st) => st * this.scale >= 46) ?? 1000;
    const minor = major / 5;
    const showMinor = minor * this.scale >= 7;
    ctx.lineWidth = 1;
    for (let u = Math.ceil(uA / minor) * minor; u <= uB; u += minor) {
      const isMajor = Math.abs(u / major - Math.round(u / major)) < 1e-6;
      if (!isMajor && !showMinor) continue;
      ctx.strokeStyle = isMajor ? "#262c35" : "#1a1e25";
      ctx.beginPath(); ctx.moveTo(Math.round(this.X(u)) + 0.5, 0); ctx.lineTo(Math.round(this.X(u)) + 0.5, this.h); ctx.stroke();
    }
    for (let v = Math.ceil(vA / minor) * minor; v <= vB; v += minor) {
      const isMajor = Math.abs(v / major - Math.round(v / major)) < 1e-6;
      if (!isMajor && !showMinor) continue;
      ctx.strokeStyle = isMajor ? "#262c35" : "#1a1e25";
      ctx.beginPath(); ctx.moveTo(0, Math.round(this.Y(v)) + 0.5); ctx.lineTo(this.w, Math.round(this.Y(v)) + 0.5); ctx.stroke();
    }
    ctx.fillStyle = COLORS.text2;
    ctx.font = "500 10px JetBrains Mono, ui-monospace, monospace";
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    for (let u = Math.ceil(uA / major) * major; u <= uB; u += major) if (this.X(u) > 24) ctx.fillText(`${Math.round(u)}`, this.X(u) + 3, 4);
    ctx.textBaseline = "bottom";
    for (let v = Math.ceil(vA / major) * major; v <= vB; v += major) if (this.Y(v) > 18) ctx.fillText(`${Math.round(v)}`, 4, this.Y(v) - 2);
    const [au, av] = AXES[s.orient];
    ctx.fillStyle = COLORS.text;
    ctx.font = "600 11px Inter Variable, system-ui, sans-serif";
    ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(`${au} →`, this.w - 8, this.h - 6);
    ctx.save(); ctx.translate(14, 40); ctx.rotate(-Math.PI / 2); ctx.textAlign = "right"; ctx.textBaseline = "top";
    ctx.fillText(`${av} →`, 0, -4); ctx.restore();

    // Right lung (observed only).
    if (s.showRight && fs.contourRight.loops2.length) {
      const p = this.path(fs.contourRight.loops2);
      ctx.fillStyle = COLORS.alpha(COLORS.contralateral, 0.08); ctx.fill(p, "evenodd");
      ctx.strokeStyle = COLORS.contralateral; ctx.lineWidth = 1.4; ctx.stroke(p);
    }
    // Reference (PCA mean shape) contour.
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = COLORS.reference; ctx.lineWidth = 1.2;
    ctx.stroke(this.path(fs.contourRef.loops2));
    ctx.setLineDash([]);
    // Observed cross-section now.
    const cur = this.path(fs.contour.loops2);
    ctx.fillStyle = "rgba(232,235,239,0.09)"; ctx.fill(cur, "evenodd");
    ctx.strokeStyle = COLORS.observed; ctx.lineWidth = 2; ctx.stroke(cur);

    // Interior grid points near the plane (|w| < 6 mm).
    if (s.sliceMode === "fixed") {
      const p = fs.plane;
      for (let i = ds.Ns; i < ds.N; i++) {
        const [u, v, w] = toPlane(p, fs.left[3 * i], fs.left[3 * i + 1], fs.left[3 * i + 2]);
        if (Math.abs(w) > 6) continue;
        ctx.globalAlpha = 0.25 + 0.6 * (1 - Math.abs(w) / 6);
        ctx.fillStyle = COLORS.observed;
        ctx.beginPath(); ctx.arc(this.X(u), this.Y(v), 1.8, 0, Math.PI * 2); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    // Material slice: displacement arrows from the reference position, coloured by out-of-plane w.
    const M = fs.material;
    if (M && s.sliceMode === "material") {
      // Subsample by screen spacing (one tissue point per ~11 px cell) so arrows stay readable at any zoom.
      const n = M.ref2.length / 2, cell = 11, taken = new Set<number>(), keep: number[] = [];
      for (let i = 0; i < n; i++) {
        const key = Math.floor(this.X(M.ref2[2 * i]) / cell) * 4096 + Math.floor(this.Y(M.ref2[2 * i + 1]) / cell);
        if (!taken.has(key)) { taken.add(key); keep.push(i); }
      }
      const arrows = new Path2D();
      for (const i of keep) {
        const x0 = this.X(M.ref2[2 * i]), y0 = this.Y(M.ref2[2 * i + 1]), x1 = this.X(M.cur2[3 * i]), y1 = this.Y(M.cur2[3 * i + 1]);
        arrows.moveTo(x0, y0); arrows.lineTo(x1, y1);
        const L = Math.hypot(x1 - x0, y1 - y0);
        if (L > 5) { // arrow head
          const ux = (x1 - x0) / L, uy = (y1 - y0) / L;
          arrows.moveTo(x1 - 4 * ux - 2.6 * uy, y1 - 4 * uy + 2.6 * ux); arrows.lineTo(x1, y1); arrows.lineTo(x1 - 4 * ux + 2.6 * uy, y1 - 4 * uy - 2.6 * ux);
        }
      }
      ctx.strokeStyle = "rgba(232,235,239,0.62)"; ctx.lineWidth = 1.1; ctx.stroke(arrows);
      for (const i of keep) {
        ctx.fillStyle = COLORS.diverge(Math.max(-1, Math.min(1, M.cur2[3 * i + 2] / 12)));
        ctx.beginPath(); ctx.arc(this.X(M.ref2[2 * i]), this.Y(M.ref2[2 * i + 1]), 2.1, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Forecast contour and the observed contour at the same future time.
    if (fs.contourTruthFuture && s.ghost === "future") {
      ctx.setLineDash([1.5, 3]); ctx.strokeStyle = "rgba(232,235,239,0.55)"; ctx.lineWidth = 1.2;
      ctx.stroke(this.path(fs.contourTruthFuture.loops2)); ctx.setLineDash([]);
    }
    if (fs.contourPred) {
      ctx.setLineDash([7, 4]); ctx.strokeStyle = COLORS.ai; ctx.lineWidth = 2;
      ctx.stroke(this.path(fs.contourPred.loops2)); ctx.setLineDash([]);
    }

    // Centroid with its last 6 s trail.
    const ser = this.engine.series;
    if (fs.contour.area > 0 && ser.version >= 0) {
      const k = fs.k, k0 = Math.max(0, k - Math.round(6 / ds.dt));
      ctx.strokeStyle = "rgba(232,235,239,0.45)"; ctx.lineWidth = 1.2;
      ctx.beginPath();
      let started = false;
      for (let t = k0; t <= k; t++) {
        if (ser.area[t] <= 0) { started = false; continue; }
        const x = this.X(ser.cu[t]), y = this.Y(ser.cv[t]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      if (started) ctx.lineTo(this.X(fs.contour.cu), this.Y(fs.contour.cv));
      ctx.stroke();
      const x = this.X(fs.contour.cu), y = this.Y(fs.contour.cv);
      ctx.strokeStyle = COLORS.observed; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y); ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6); ctx.stroke();
    }

    // Target point: visible when within 25 mm of the plane (fades with distance).
    const T = fs.target;
    if (T) {
      const [u, v, w] = toPlane(fs.plane, ...T.pos);
      const a = Math.max(0, 1 - Math.abs(w) / 25);
      if (a > 0) {
        ctx.globalAlpha = 0.35 + 0.65 * a;
        if (T.pred) {
          const [pu, pv] = toPlane(fs.plane, ...T.pred);
          ctx.setLineDash([4, 3]); ctx.strokeStyle = COLORS.ai; ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(this.X(u), this.Y(v)); ctx.lineTo(this.X(pu), this.Y(pv)); ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath(); ctx.arc(this.X(pu), this.Y(pv), 6, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.fillStyle = COLORS.target;
        ctx.strokeStyle = COLORS.surface; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(this.X(u), this.Y(v), 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = COLORS.text; ctx.font = "500 10px JetBrains Mono, monospace"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(`w=${w >= 0 ? "+" : ""}${w.toFixed(1)}`, this.X(u) + 9, this.Y(v));
        ctx.globalAlpha = 1;
      }
    }

    // Scale bar.
    ctx.fillStyle = COLORS.text2;
    const sb = 20 * this.scale;
    ctx.fillRect(this.w - 14 - sb, this.h - 26, sb, 2);
    ctx.font = "500 10px Inter Variable, system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText("20 mm", this.w - 14 - sb / 2, this.h - 28);

    // Hover crosshair + coordinates.
    if (this.hover) {
      const [u, v] = this.hover;
      const x = this.X(u), y = this.Y(v);
      ctx.strokeStyle = "rgba(232,235,239,0.25)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, this.h); ctx.moveTo(0, y + 0.5); ctx.lineTo(this.w, y + 0.5); ctx.stroke();
      const P = fromPlane(fs.plane, u, v);
      this.readout.innerHTML = `(u, v) = (${u.toFixed(1)}, ${v.toFixed(1)}) mm<br>(x, y, z) = (${P.map((c) => c.toFixed(1)).join(", ")}) mm<br><span class="muted">clic: colocar objetivo aquí</span>`;
      this.readout.hidden = false;
    } else this.readout.hidden = true;

    this.updateOffsetLabel();
  }

  private updateOffsetLabel(): void {
    const { axis, value } = this.engine.planeCoordinate();
    this.offsetLabel.textContent = `Posición del plano: ${axis} = ${value.toFixed(1)} mm`;
  }

  /** Metric chips (lower rate: includes a rasterised Dice). */
  updateChips(fs: FrameState): void {
    const c = fs.contour, r = fs.contourRef;
    const dA = r.area > 0 ? (c.area / r.area - 1) * 100 : NaN;
    const dC = c.area > 0 && r.area > 0 ? Math.hypot(c.cu - r.cu, c.cv - r.cv) : NaN;
    const dice = this.engine.computeDice();
    const predA = fs.contourPred?.area ?? NaN;
    const fmt = (v: number, d = 1): string => (Number.isFinite(v) ? v.toFixed(d) : "—");
    const h = store.s.horizon * this.ds.dt;
    this.chips.innerHTML = `
      <div class="chip" title="Área de la sección del pulmón izquierdo en el plano; comparada con la sección de la forma media μ">
        <span>Área del corte</span><b>${fmt(c.area / 100, 1)}<em>cm²</em></b>
        <small>${Number.isFinite(dA) ? (dA >= 0 ? "+" : "") + dA.toFixed(1) : "—"} % vs μ</small></div>
      <div class="chip" title="Centroide de la sección en coordenadas del plano (u, v)">
        <span>Centroide (u, v)</span><b>${fmt(c.cu)}, ${fmt(c.cv)}<em>mm</em></b>
        <small>|Δ| ${fmt(dC)} mm vs μ</small></div>
      <div class="chip ai" title="Coincidencia entre el corte predicho por la IA y el corte real en t + h (Dice: 1 = idéntico)">
        <span>IA a +${h.toFixed(2)} s</span><b>Dice ${dice === null ? "—" : dice.toFixed(3)}</b>
        <small>${dice === null ? "sin futuro grabado" : `área pred. ${fmt(predA / 100, 1)} cm²`}</small></div>`;
  }
}
