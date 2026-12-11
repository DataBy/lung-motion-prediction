// "Proceso matemático": a draggable window that walks through every step of the forecast and of
// the slice geometry with the live numbers of the current frame (traced by the backend).
import katex from "katex";
import "katex/dist/katex.min.css";
import gsap from "gsap";
import type uPlot from "uplot";
import { fetchTrace, type Trace, type Arr } from "../core/api";
import { crWeights, type Dataset } from "../core/dataset";
import type { Engine, FrameState } from "../core/engine";
import { store } from "../core/store";
import { drawBars, drawHeatmap, lineChart } from "./charts";
import { COLORS, SPLIT_LABEL } from "./theme";
import { icon } from "./icons";

const STEPS = ["Datos", "PCA", "Normalización", "LSTM", "Cabeza MLP", "Reconstrucción", "Corte", "Error", "Física"];
const GATE_NAMES: Record<string, string> = { i: "entrada i", f: "olvido f", o: "salida o", g: "candidato g", c: "celda C", h: "oculto h" };

const tex = (s: string, display = true): string => katex.renderToString(s, { throwOnError: false, displayMode: display, strict: false });
const n = (v: number, d = 2): string => (Number.isFinite(v) ? v.toFixed(d) : "\\text{—}");
const vec = (a: ArrayLike<number>, d = 1, m = 4): string =>
  `[\\,${Array.from(a).slice(0, m).map((v) => n(v, d)).join(",\\ ")}${a.length > m ? ",\\ \\dots" : ""}\\,]`;

interface StepView { root: HTMLElement; built: boolean; update: (fs: FrameState, tr: Trace | null, traceChanged: boolean) => void }

export class MathWindow {
  readonly el: HTMLElement;
  private readonly body: HTMLElement;
  private readonly nav: HTMLElement;
  private readonly subtitle: HTMLElement;
  private readonly foot: HTMLElement;
  private trace: Trace | null = null;
  private traceFrame = -1;
  private fetching: AbortController | null = null;
  private lastFetch = 0;
  private traceVersion = 0;
  private seenVersion = -1;
  private readonly views: StepView[] = [];
  private layer = 0;
  private gate: keyof Trace["layers"][number] = "f";
  private charts: Record<string, uPlot> = {};

  constructor(host: HTMLElement, private readonly ds: Dataset, private readonly engine: Engine) {
    this.el = document.createElement("section");
    this.el.className = "math-window";
    this.el.setAttribute("role", "dialog");
    this.el.setAttribute("aria-label", "Proceso matemático");
    this.el.hidden = true;
    this.el.innerHTML = `
      <header class="mw-head">
        <div class="mw-title">${icon("sigma", 18)}<div><b>Proceso matemático</b><small class="mw-sub muted"></small></div></div>
        <div class="mw-actions">
          <button class="btn icon-btn ghost" data-act="max" aria-label="Maximizar ventana">${icon("maximize", 16)}</button>
          <button class="btn icon-btn ghost" data-act="close" aria-label="Cerrar ventana">${icon("close", 16)}</button>
        </div>
      </header>
      <nav class="mw-steps" role="tablist">${STEPS.map((s, i) => `<button role="tab" data-step="${i}"><i>${i + 1}</i>${s}</button>`).join("")}</nav>
      <div class="mw-body"></div>
      <footer class="mw-foot muted"></footer>`;
    host.appendChild(this.el);
    this.body = this.el.querySelector(".mw-body")!;
    this.nav = this.el.querySelector(".mw-steps")!;
    this.subtitle = this.el.querySelector(".mw-sub")!;
    this.foot = this.el.querySelector(".mw-foot")!;
    for (let i = 0; i < STEPS.length; i++) {
      const root = document.createElement("div");
      root.className = "mw-step";
      root.hidden = true;
      this.body.appendChild(root);
      this.views.push({ root, built: false, update: () => {} });
    }
    this.nav.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) =>
      b.addEventListener("click", () => store.set({ mathTab: Number(b.dataset.step) })));
    this.el.querySelector('[data-act="close"]')!.addEventListener("click", () => store.set({ mathOpen: false }));
    this.el.querySelector('[data-act="max"]')!.addEventListener("click", () => this.el.classList.toggle("max"));
    this.bindDrag();
    store.on(["mathOpen"], (s) => (s.mathOpen ? this.open() : this.close()));
    store.on(["mathTab"], () => this.showTab());
    this.el.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { store.set({ mathOpen: false }); return; }
      // ARIA tabs pattern: ←/→ on the step bar moves between steps (and does not scrub the timeline).
      if ((e.target as HTMLElement).closest('[role="tab"]') && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
        e.preventDefault(); e.stopPropagation();
        const t = Math.max(0, Math.min(STEPS.length - 1, store.s.mathTab + (e.key === "ArrowRight" ? 1 : -1)));
        store.set({ mathTab: t });
        this.nav.querySelector<HTMLButtonElement>(`[data-step="${t}"]`)?.focus();
      }
    });
  }

  // ------------------------------------------------------------------ window chrome
  private open(): void {
    this.el.hidden = false;
    this.showTab();
    gsap.fromTo(this.el, { opacity: 0, y: 18, scale: 0.97 }, { opacity: 1, y: 0, scale: 1, duration: 0.42, ease: "power3.out" });
    this.el.querySelector<HTMLButtonElement>(`[data-step="${store.s.mathTab}"]`)?.focus();
  }

  private close(): void {
    gsap.to(this.el, { opacity: 0, y: 12, scale: 0.98, duration: 0.22, ease: "power2.in", onComplete: () => { this.el.hidden = true; } });
  }

  private bindDrag(): void {
    const head = this.el.querySelector<HTMLElement>(".mw-head")!;
    let sx = 0, sy = 0, ox = 0, oy = 0, dragging = false;
    head.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button") || this.el.classList.contains("max")) return;
      dragging = true; sx = e.clientX; sy = e.clientY;
      const r = this.el.getBoundingClientRect(); ox = r.left; oy = r.top;
      head.setPointerCapture(e.pointerId);
    });
    head.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const x = Math.min(Math.max(ox + e.clientX - sx, 8 - this.el.offsetWidth + 120), innerWidth - 120);
      const y = Math.min(Math.max(oy + e.clientY - sy, 8), innerHeight - 60);
      Object.assign(this.el.style, { left: `${x}px`, top: `${y}px`, right: "auto", bottom: "auto" });
    });
    head.addEventListener("pointerup", () => { dragging = false; });
  }

  private showTab(): void {
    const t = store.s.mathTab;
    this.nav.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) => b.setAttribute("aria-selected", String(Number(b.dataset.step) === t)));
    this.views.forEach((v, i) => {
      if (i === t) {
        if (!v.built) { this.build(i); v.built = true; }
        v.root.hidden = false;
        gsap.fromTo(v.root, { opacity: 0, x: 10 }, { opacity: 1, x: 0, duration: 0.28, ease: "power2.out" });
      } else v.root.hidden = true;
    });
    this.seenVersion = -1;
  }

  // ------------------------------------------------------------------ data
  private maybeFetch(fs: FrameState): void {
    const k = Math.round(fs.f);
    if (store.s.modeExplorer >= 0 || k < this.ds.Tin - 1 || k === this.traceFrame) return;
    const now = performance.now();
    if (now - this.lastFetch < (store.s.playing ? 350 : 60)) return;
    this.lastFetch = now;
    this.fetching?.abort();
    const ctl = new AbortController();
    this.fetching = ctl;
    this.traceFrame = k;
    fetchTrace(k, ctl.signal).then((tr) => {
      if (ctl.signal.aborted) return;
      this.trace = tr; this.traceVersion++;
    }).catch((e: unknown) => { if ((e as Error).name !== "AbortError") this.foot.textContent = `Error al trazar: ${(e as Error).message}`; });
  }

  tick(fs: FrameState): void {
    if (!store.s.mathOpen) return;
    this.maybeFetch(fs);
    const tr = this.trace;
    const k = Math.round(fs.f);
    this.subtitle.innerHTML = tr?.frame !== null && tr?.frame !== undefined
      ? `ventana cuadros ${tr.window![0]}–${tr.window![1]} · t = ${(tr.frame * this.ds.dt).toFixed(2)} s · <span class="split ${tr.split}">${SPLIT_LABEL[tr.split] ?? tr.split}</span>`
      : k < this.ds.Tin - 1 ? `se necesitan ${this.ds.Tin} cuadros observados (k ≥ ${this.ds.Tin - 1})` : "calculando…";
    if (tr) {
      this.foot.innerHTML = `Paridad NumPy vs ONNX Runtime: máx |Δ| = <b>${tr.parity_max_abs.toExponential(1)}</b> · motor oficial
        <code>LungMotionPredictor.predict</code>: ${tr.timing.official_ms.toFixed(2)} ms · traza NumPy: ${tr.timing.numpy_ms.toFixed(1)} ms ·
        ←/→ sobre los pasos para navegar`;
    }
    const changed = this.traceVersion !== this.seenVersion;
    this.seenVersion = this.traceVersion;
    this.views[store.s.mathTab].update(fs, tr, changed);
  }

  // ------------------------------------------------------------------ steps
  private build(i: number): void {
    const v = this.views[i];
    const r = v.root;
    const ds = this.ds, meta = ds.meta;
    const h = (): number => store.s.horizon;
    switch (i) {
      case 0: {
        r.innerHTML = `
          <p class="lead">El modelo recibe las últimas <b>${ds.Tin}</b> mallas observadas del pulmón izquierdo
          (${(ds.Tin * ds.dt).toFixed(1)} s de respiración a ${(1 / ds.dt).toFixed(2)} Hz): ${ds.Ns} vértices de superficie +
          ${ds.N - ds.Ns} puntos internos de la rejilla, todos en milímetros.</p>
          <div class="eq">${tex(`X_k = \\big[\\,x_{k-${ds.Tin - 1}},\\;\\dots,\\;x_k\\,\\big] \\in \\mathbb{R}^{${ds.Tin}\\times ${ds.N}\\times 3},\\qquad x_t\\in\\mathbb{R}^{${ds.N}\\times3}`)}</div>
          <div class="eq live" data-live="k"></div>
          <figure><figcaption>Volumen del pulmón izquierdo alrededor de la ventana · <span class="sw-inline light"></span> entrada del modelo ·
            <span class="sw-inline ai"></span> horizonte que se predice</figcaption><div class="chart" data-chart="vol"></div></figure>
          <div class="kv" data-live="kv"></div>`;
        this.charts.vol = lineChart(r.querySelector('[data-chart="vol"]')!, [{ label: "Volumen", color: COLORS.observed, width: 1.6 }],
          { height: 150, yLabel: "ml", xFmt: (x) => `${x.toFixed(0)}s`, nowLine: () => store.s.frame * ds.dt });
        this.charts.vol.hooks.drawClear = [(u: uPlot) => {
          const k = Math.round(store.s.frame);
          const x0 = u.valToPos(Math.max(0, k - ds.Tin + 1) * ds.dt, "x", true), x1 = u.valToPos(k * ds.dt, "x", true);
          const x2 = u.valToPos(Math.min(ds.T - 1, k + h()) * ds.dt, "x", true);
          const { top, height } = u.bbox;
          u.ctx.fillStyle = "rgba(232,235,239,0.08)"; u.ctx.fillRect(x0, top, x1 - x0, height);
          u.ctx.fillStyle = COLORS.alpha(COLORS.ai, 0.22); u.ctx.fillRect(x1, top, x2 - x1, height);
        }];
        v.update = (fs) => {
          const k = Math.round(fs.f);
          r.querySelector('[data-live="k"]')!.innerHTML = tex(`k = ${k},\\quad t_k = k\\,\\Delta t = ${k}\\times ${n(ds.dt, 4)} = ${n(k * ds.dt, 2)}\\ \\text{s}`);
          const k0 = Math.max(0, k - 40), k1 = Math.min(ds.T - 1, k + 12);
          const xs: number[] = [], ys: number[] = [];
          for (let t = k0; t <= k1; t++) { xs.push(t * ds.dt); ys.push(ds.signal(2, t)); }
          this.charts.vol.setData([xs, ys], true);
          const split = ds.splitOf(k);
          r.querySelector('[data-live="kv"]')!.innerHTML = `
            <div><span>Tensor de entrada</span><b>${ds.Tin} × ${ds.N} × 3 = ${(ds.Tin * ds.N * 3).toLocaleString("es")}</b></div>
            <div><span>Cuadros usados</span><b>${Math.max(0, k - ds.Tin + 1)} – ${k}</b></div>
            <div><span>Δt</span><b>${ds.dt.toFixed(4)} s</b></div>
            <div><span>Partición</span><b class="split ${split}">${SPLIT_LABEL[split]}</b></div>`;
        };
        break;
      }
      case 1: {
        const ev = meta.explained_ratio;
        const cum = ev.reduce<number[]>((acc, x) => [...acc, (acc[acc.length - 1] ?? 0) + x], []);
        r.innerHTML = `
          <p class="lead">Cada malla se aplana a un vector de ${ds.N * 3} coordenadas y se proyecta sobre ${ds.K} <b>modos de deformación</b>
          (componentes principales) aprendidos en el entrenamiento. Así el LSTM trabaja con ${ds.K} números por cuadro en vez de ${ds.N * 3}.</p>
          <div class="eq">${tex(`c_t = \\big(\\operatorname{vec}(x_t) - \\mu\\big)\\,W^{\\top},\\qquad W\\in\\mathbb{R}^{${ds.K}\\times ${ds.N * 3}},\\quad W W^{\\top} = I_{${ds.K}}`)}</div>
          <div class="eq">${tex(`\\tilde{x}_t = \\mu + c_t\\,W \\qquad \\text{(reconstrucción: RMSE}_{\\text{entrenamiento}} = ${n(meta.metrics.pca_reconstruction_rmse, 3)}\\ \\text{mm)}`)}</div>
          <div class="eq live" data-live="c"></div>
          <div class="grid2">
            <figure><figcaption>Varianza explicada por modo (barras) y acumulada (línea), medida en toda la secuencia ·
              modo 1: <b>${(ev[0] * 100).toFixed(1)} %</b> · 3 modos: ${(cum[2] * 100).toFixed(1)} % · ${ev.length} modos: ${(cum[ev.length - 1] * 100).toFixed(2)} %</figcaption><canvas class="cv" data-cv="ev"></canvas></figure>
            <figure><figcaption>Coeficientes en la ventana · real vs. predicción IA (modos 1–3)</figcaption>
              <div class="chart" data-chart="pc0"></div><div class="chart" data-chart="pc1"></div><div class="chart" data-chart="pc2"></div></figure>
          </div>
          <div class="mode-row"><span>Ver un modo deformando el pulmón en 3D:</span>
            ${[0, 1, 2, 3, 4, 5].map((m) => `<button class="btn small" data-mode="${m}">Modo ${m + 1}</button>`).join("")}
            <button class="btn small ghost" data-mode="-1">Detener</button></div>`;
        const evCanvas = r.querySelector<HTMLCanvasElement>('[data-cv="ev"]')!;
        requestAnimationFrame(() => drawBars(evCanvas, ev, { color: COLORS.ai, lo: 0, hi: 1, labels: ev.map((_, j) => `${j + 1}`), line: cum, lineColor: COLORS.observed, yFmt: (x) => `${Math.round(x * 100)}%` }));
        for (let m = 0; m < 3; m++) {
          this.charts[`pc${m}`] = lineChart(r.querySelector(`[data-chart="pc${m}"]`)!, [
            { label: "Real", color: COLORS.observed, width: 1.5, points: true },
            { label: "IA", color: COLORS.ai, width: 1.8, dash: [5, 3], points: true },
          ], { height: 74, yLabel: `c${m + 1}`, xFmt: (x) => `${x >= 0 ? "+" : ""}${x.toFixed(0)}` });
        }
        r.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((b) => b.addEventListener("click", () => store.set({ modeExplorer: Number(b.dataset.mode) })));
        v.update = (_fs, tr, changed) => {
          r.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === store.s.modeExplorer));
          if (!tr || !changed) return;
          const c = tr.coeffs, K = ds.K, last = c.data.subarray((ds.Tin - 1) * K, ds.Tin * K);
          r.querySelector('[data-live="c"]')!.innerHTML = tex(`c_{${tr.frame}} = ${vec(last, 1, 5)}\\ \\text{mm}\\qquad \\text{RMSE de reconstrucción en } k:\\ ${n(ds.signal(4, tr.frame ?? 0), 3)}\\ \\text{mm}`);
          const dc = tr.deltas_c;
          for (let m = 0; m < 3; m++) {
            const xs: number[] = [], real: (number | null)[] = [], ai: (number | null)[] = [];
            for (let t = -(ds.Tin - 1); t <= ds.H; t++) {
              const fr = (tr.frame ?? 0) + t;
              xs.push(t * ds.dt);
              real.push(fr >= 0 && fr < ds.T ? ds.coeffs[fr * K + m] : null);
              ai.push(t < 0 ? null : t === 0 ? last[m] : last[m] + dc.data[(t - 1) * K + m]);
            }
            this.charts[`pc${m}`].setData([xs, real, ai], true);
          }
        };
        break;
      }
      case 2: {
        r.innerHTML = `
          <p class="lead">Los coeficientes tienen escalas muy distintas (el modo 1 —la respiración— domina). Se estandarizan con la media y
          la desviación estándar del entrenamiento para que el LSTM vea todas las entradas en la misma escala.</p>
          <div class="eq">${tex(`z_t = (c_t - m) \\oslash s,\\qquad s = ${vec(meta.coeff_scale, 1, 6)}`)}</div>
          <figure><figcaption>Matriz de entrada <i>Z</i> (filas: tiempo t−15 … t; columnas: modos 1…16) · azul &lt; 0 &lt; rojo</figcaption>
            <div class="heat-wrap"><div class="heat-y"><span>t−15</span><span>t</span></div><canvas class="cv heat" data-cv="z"></canvas></div>
            <div class="heat-x"><span>modo 1</span><span>modo 16</span></div></figure>
          <div class="eq live" data-live="z"></div>`;
        v.update = (_fs, tr, changed) => {
          if (!tr || !changed) return;
          const z = tr.z;
          drawHeatmap(r.querySelector('[data-cv="z"]')!, z.data, z.shape[0], z.shape[1], { diverging: true, lo: -3, hi: 3 });
          let mx = 0; for (const x of z.data) mx = Math.max(mx, Math.abs(x));
          const last = z.data.subarray((ds.Tin - 1) * ds.K);
          r.querySelector('[data-live="z"]')!.innerHTML = tex(`z_{${tr.frame}} = ${vec(last, 2, 6)},\\qquad \\max|z| = ${n(mx, 2)}`);
        };
        break;
      }
      case 3: {
        r.innerHTML = `
          <p class="lead">Dos capas LSTM de ${meta.config.model.hidden_dim} unidades leen la secuencia z<sub>1</sub>…z<sub>16</sub>. Las compuertas
          (valores entre 0 y 1) deciden qué recordar, qué olvidar y qué emitir. Valores recalculados en NumPy con los pesos del ONNX.</p>
          <div class="eq">${tex(`\\begin{aligned}
            i_t &= \\sigma(W_i z_t + R_i h_{t-1} + b_i) &\\quad f_t &= \\sigma(W_f z_t + R_f h_{t-1} + b_f)\\\\
            o_t &= \\sigma(W_o z_t + R_o h_{t-1} + b_o) &\\quad g_t &= \\tanh(W_g z_t + R_g h_{t-1} + b_g)\\\\
            C_t &= f_t \\odot C_{t-1} + i_t \\odot g_t &\\quad h_t &= o_t \\odot \\tanh(C_t)
          \\end{aligned}`)}</div>
          <div class="controls-row">
            <div class="seg small" role="radiogroup" aria-label="Capa">${[0, 1].map((l) => `<button role="radio" data-layer="${l}">Capa ${l + 1}</button>`).join("")}</div>
            <div class="seg small" role="radiogroup" aria-label="Señal">${["i", "f", "o", "g", "c", "h"].map((g) => `<button role="radio" data-gate="${g}">${GATE_NAMES[g]}</button>`).join("")}</div>
          </div>
          <figure><figcaption data-live="cap"></figcaption>
            <div class="heat-wrap"><div class="heat-y"><span>t−15</span><span>t</span></div><canvas class="cv heat wide" data-cv="gate"></canvas></div>
            <div class="heat-x"><span>unidad 1</span><span>unidad ${meta.config.model.hidden_dim}</span></div></figure>
          <figure><figcaption>Promedio de cada compuerta sobre las unidades, paso a paso</figcaption><div class="chart" data-chart="gates"></div>
            <div class="legend-inline"><span><i class="ln" style="border-color:#e24d8b"></i>entrada i</span><span><i class="ln" style="border-color:#0aac23"></i>olvido f</span><span><i class="ln" style="border-color:#9887ef"></i>salida o</span></div></figure>
          <div class="kv" data-live="kv"></div>`;
        this.charts.gates = lineChart(r.querySelector('[data-chart="gates"]')!, [
          { label: "i", color: "#e24d8b", width: 1.8, points: true }, { label: "f", color: "#0aac23", width: 1.8, points: true },
          { label: "o", color: "#9887ef", width: 1.8, points: true },
        ], { height: 120, yRange: [0, 1], xFmt: (x) => `t${x >= 0 ? "+" : ""}${x.toFixed(0)}` });
        const sync = (): void => {
          r.querySelectorAll<HTMLButtonElement>("[data-layer]").forEach((b) => b.setAttribute("aria-checked", String(Number(b.dataset.layer) === this.layer)));
          r.querySelectorAll<HTMLButtonElement>("[data-gate]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.gate === this.gate)));
        };
        r.querySelectorAll<HTMLButtonElement>("[data-layer]").forEach((b) => b.addEventListener("click", () => { this.layer = Number(b.dataset.layer); sync(); this.seenVersion = -1; }));
        r.querySelectorAll<HTMLButtonElement>("[data-gate]").forEach((b) => b.addEventListener("click", () => { this.gate = b.dataset.gate as typeof this.gate; sync(); this.seenVersion = -1; }));
        sync();
        v.update = (_fs, tr, changed) => {
          if (!tr || !changed) return;
          const L = tr.layers[this.layer];
          const a: Arr = L[this.gate];
          const signed = this.gate === "g" || this.gate === "c" || this.gate === "h";
          drawHeatmap(r.querySelector('[data-cv="gate"]')!, a.data, a.shape[0], a.shape[1], signed ? { diverging: true } : { lo: 0, hi: 1 });
          r.querySelector('[data-live="cap"]')!.textContent = `Capa ${this.layer + 1} · ${GATE_NAMES[this.gate]} (filas: tiempo; columnas: unidades) · ${signed ? "azul < 0 < rojo" : "oscuro = 0, claro = 1"}`;
          const xs: number[] = [], mean = (A: Arr, t: number): number => { let s = 0; const H = A.shape[1]; for (let j = 0; j < H; j++) s += A.data[t * H + j]; return s / H; };
          const ii: number[] = [], ff: number[] = [], oo: number[] = [];
          for (let t = 0; t < ds.Tin; t++) { xs.push(t - (ds.Tin - 1)); ii.push(mean(L.i, t)); ff.push(mean(L.f, t)); oo.push(mean(L.o, t)); }
          this.charts.gates.setData([xs, ii, ff, oo], true);
          const hl = tr.layers[1].h.data.subarray((ds.Tin - 1) * 128);
          let nh = 0; for (const x of hl) nh += x * x;
          r.querySelector('[data-live="kv"]')!.innerHTML = `
            <div><span>‖h<sub>16</sub>‖ (capa 2)</span><b>${Math.sqrt(nh).toFixed(3)}</b></div>
            <div><span>f̄ último paso (retención)</span><b>${ff[ff.length - 1].toFixed(3)}</b></div>
            <div><span>Parámetros totales</span><b>${meta.n_parameters.toLocaleString("es")}</b></div>
            <div><span>Arquitectura</span><b>${meta.config.model.num_layers}×LSTM(${meta.config.model.hidden_dim}) + MLP</b></div>`;
        };
        break;
      }
      case 4: {
        r.innerHTML = `
          <p class="lead">El último estado oculto de la capa 2 pasa por un perceptrón: una capa lineal, la activación GELU y otra capa lineal
          que produce de una vez los <b>${ds.H} pasos futuros × ${ds.K} modos</b> (como cambios respecto al último cuadro observado).</p>
          <div class="eq">${tex(`a = W_1\\,h^{(2)}_{16} + b_1 \\in\\mathbb{R}^{128},\\qquad \\operatorname{GELU}(a) = a\\,\\Phi(a),\\qquad \\Delta z = W_2\\,\\operatorname{GELU}(a) + b_2 \\in\\mathbb{R}^{${ds.H}\\times${ds.K}}`)}</div>
          <div class="grid2">
            <figure><figcaption>GELU y dónde caen las 128 pre-activaciones <i>a</i></figcaption><canvas class="cv" data-cv="gelu"></canvas></figure>
            <figure><figcaption>Salida Δz (filas: +1…+${ds.H} pasos; columnas: modos) · azul &lt; 0 &lt; rojo</figcaption><canvas class="cv heat" data-cv="dz"></canvas></figure>
          </div>
          <div class="eq live" data-live="dz"></div>`;
        v.update = (_fs, tr, changed) => {
          if (!tr || !changed) return;
          drawGelu(r.querySelector('[data-cv="gelu"]')!, tr.head_pre.data);
          drawHeatmap(r.querySelector('[data-cv="dz"]')!, tr.deltas_z.data, ds.H, ds.K, { diverging: true });
          const row = tr.deltas_z.data.subarray((h() - 1) * ds.K, h() * ds.K);
          r.querySelector('[data-live="dz"]')!.innerHTML = tex(`\\Delta z_{+${h()}} = ${vec(row, 3, 6)}`);
        };
        break;
      }
      case 5: {
        r.innerHTML = `
          <p class="lead">Se deshace la estandarización y los cambios de coeficientes se convierten en desplazamientos de los ${ds.N} vértices
          con la misma base PCA. La malla futura es el último cuadro observado más ese desplazamiento.</p>
          <div class="eq">${tex(`\\Delta c_h = \\Delta z_h \\odot s,\\qquad D_h = \\Delta c_h\\,W \\;\\to\\; \\mathbb{R}^{${ds.N}\\times 3},\\qquad \\hat{x}_{k+h} = x_k + D_h`)}</div>
          <div class="eq live" data-live="dc"></div>
          <div class="grid2">
            <figure><figcaption data-live="cap1"></figcaption><canvas class="cv" data-cv="dc"></canvas></figure>
            <figure><figcaption data-live="cap2"></figcaption><canvas class="cv" data-cv="hist"></canvas></figure>
          </div>
          <div class="kv" data-live="kv"></div>`;
        v.update = (_fs, tr, changed) => {
          if (!tr || !changed) return;
          const H = h();
          const dc = Array.from(tr.deltas_c.data.subarray((H - 1) * ds.K, H * ds.K));
          r.querySelector('[data-live="dc"]')!.innerHTML = tex(`\\Delta c_{+${H}} = ${vec(dc, 2, 5)}\\ \\text{mm},\\qquad \\overline{\\lVert D_{+${H}}\\rVert} = ${n(tr.displacement.mean_mm[H - 1], 2)}\\ \\text{mm}`);
          r.querySelector('[data-live="cap1"]')!.textContent = `Δc por modo para +${(H * ds.dt).toFixed(2)} s (mm en espacio PCA)`;
          const m = Math.max(...dc.map(Math.abs), 1e-6);
          drawBars(r.querySelector('[data-cv="dc"]')!, dc, { color: COLORS.ai, lo: -m, hi: m, labels: dc.map((_, j) => `${j + 1}`), yFmt: (x) => x.toFixed(1) });
          const mag = tr.displacement.magnitude_last.data;
          const bins = 16, mx = Math.max(...mag, 1e-6), hist = new Array<number>(bins).fill(0);
          for (const x of mag) hist[Math.min(bins - 1, Math.floor((x / mx) * bins))]++;
          r.querySelector('[data-live="cap2"]')!.textContent = `Histograma de |D| por vértice a +${(ds.H * ds.dt).toFixed(2)} s (0 – ${mx.toFixed(1)} mm)`;
          drawBars(r.querySelector('[data-cv="hist"]')!, hist, { color: COLORS.ai, labels: hist.map((_, j) => (j % 4 === 0 ? ((j * mx) / bins).toFixed(1) : "")), yFmt: (x) => x.toFixed(0) });
          r.querySelector('[data-live="kv"]')!.innerHTML = [1, 2, 3, 4].map((hh) => `<div><span>+${(hh * ds.dt).toFixed(2)} s · media / p95 / máx</span>
            <b>${tr.displacement.mean_mm[hh - 1].toFixed(2)} / ${tr.displacement.p95_mm[hh - 1].toFixed(2)} / ${tr.displacement.max_mm[hh - 1].toFixed(2)} mm</b></div>`).join("") +
            `<div><span>Réplica por lotes vs. motor oficial</span><b>máx |Δ| = ${meta.replay_max_abs_mm.toExponential(1)} mm</b></div>`;
        };
        break;
      }
      case 6: {
        r.innerHTML = `
          <p class="lead">El corte es la intersección de un plano con la malla triangular. Cada arista que cambia de lado aporta un punto
          (interpolación lineal); los puntos se encadenan en contornos cerrados y se miden en coordenadas del plano.</p>
          <div class="eq live" data-live="plane"></div>
          <div class="eq">${tex(`s_i = n\\cdot x_i - d,\\qquad s_a\\,s_b<0 \\;\\Rightarrow\\; p = x_a + \\frac{s_a}{s_a - s_b}\\,(x_b - x_a),\\qquad (u,v) = \\big((p-o)\\cdot e_1,\\ (p-o)\\cdot e_2\\big)`)}</div>
          <div class="eq live" data-live="edge"></div>
          <div class="eq">${tex(`A = \\tfrac12\\Big|\\sum_i (u_i v_{i+1} - u_{i+1} v_i)\\Big|,\\qquad \\bar u = \\frac{1}{6A}\\sum_i (u_i+u_{i+1})(u_i v_{i+1}-u_{i+1} v_i)`)}</div>
          <div class="eq live" data-live="area"></div>
          <div class="eq">${tex(`\\text{Objetivo (MLS):}\\quad x(X,t) = \\sum_{i=1}^{14} \\alpha_i\\, x_i(t),\\qquad \\alpha_i = w_i\\,[X_i - X;\\,1]^{\\top} M^{-1} e_4,\\qquad \\hat{x}(k+h) = x(k) + \\Delta c_{k,h}\\,B`)}</div>
          <figure><figcaption data-live="cap"></figcaption><canvas class="cv" data-cv="alpha"></canvas></figure>`;
        v.update = (fs) => {
          const p = fs.plane, c = fs.contour;
          r.querySelector('[data-live="plane"]')!.innerHTML = tex(`\\Pi:\\ n\\cdot x = d,\\quad n = (${p.n.map((x) => n(x, 3)).join(",\\ ")}),\\quad d = ${n(p.d, 2)}\\ \\text{mm},\\quad o = (${p.o.map((x) => n(x, 1)).join(",\\ ")})`);
          const sm = c.sample;
          r.querySelector('[data-live="edge"]')!.innerHTML = sm ? tex(`\\text{ej.: arista } (${sm.a},${sm.b}):\\ s_a = ${n(sm.sa, 2)},\\ s_b = ${n(sm.sb, 2)}\\ \\Rightarrow\\ \\tfrac{s_a}{s_a-s_b} = ${n(sm.t, 3)},\\ \\ p = (${sm.p.map((x) => n(x, 1)).join(",\\ ")})`)
            : tex(`\\text{el plano no corta el pulmón izquierdo en este instante}`);
          const dice = this.engine.computeDice();
          r.querySelector('[data-live="area"]')!.innerHTML = tex(`${c.nCrossings}\\ \\text{aristas cortadas},\\ ${c.loops2.length}\\ \\text{contorno(s)}:\\quad A = ${n(c.area / 100, 2)}\\ \\text{cm}^2,\\quad (\\bar u,\\bar v) = (${n(c.cu, 1)},\\ ${n(c.cv, 1)})\\ \\text{mm},\\quad \\text{Dice}(\\hat{S}, S) = \\frac{2|\\hat S\\cap S|}{|\\hat S|+|S|} = ${dice === null ? "\\text{—}" : n(dice, 3)}`);
          const T = fs.target;
          if (T) {
            const al = Array.from(T.stencil.alpha);
            const sum = al.reduce((a, b) => a + b, 0);
            r.querySelector('[data-live="cap"]')!.innerHTML = `Pesos α<sub>i</sub> del objetivo (14 vecinos de la malla) · Σα = ${sum.toFixed(4)} · posición actual (${T.pos.map((x) => x.toFixed(1)).join(", ")}) mm`;
            drawBars(r.querySelector('[data-cv="alpha"]')!, al, { color: COLORS.target, labels: al.map((_, j) => `${T.stencil.idx[j]}`), yFmt: (x) => x.toFixed(2) });
          }
        };
        break;
      }
      case 7: {
        const ts = meta.test_summary;
        r.innerHTML = `
          <p class="lead">Como la secuencia está grabada, cada predicción se compara con lo que realmente ocurrió. La referencia honesta es el
          bloque de <b>prueba</b> (cuadros ${meta.assets.split.test[0][0]}–${meta.assets.split.test[0][1] - 1}), que el modelo nunca vio.</p>
          <div class="eq">${tex(`\\operatorname{RMSE}_h = \\sqrt{\\frac{1}{3N}\\sum_{i=1}^{N}\\big\\lVert \\hat{x}_{i,k+h} - x_{i,k+h}\\big\\rVert^2}\\qquad
            \\text{persistencia: } \\hat x_{k+h} = x_k\\qquad \\text{vel. constante: } \\hat x_{k+h} = x_k + h\\,(x_k - x_{k-1})`)}</div>
          <figure><figcaption>RMSE por horizonte en el bloque de prueba (${ts.n_windows} ventanas; reproduce <code>metrics.json</code>)</figcaption>
            <canvas class="cv" data-cv="test"></canvas>
            <div class="legend-inline"><span><i class="sq" style="background:${COLORS.ai}"></i>PCA-LSTM (IA)</span><span><i class="sq" style="background:${COLORS.persistence}"></i>Persistencia</span><span><i class="sq" style="background:${COLORS.constVel}"></i>Velocidad constante</span></div></figure>
          <figure><figcaption data-live="cap"></figcaption><canvas class="cv" data-cv="live"></canvas></figure>
          <table class="mini-table mono" data-live="tbl"></table>`;
        const grouped = (cv: HTMLCanvasElement, vals: number[][]): void => {
          const flat: number[] = [], cols: string[] = [], labels: string[] = [];
          const palette = [COLORS.ai, COLORS.persistence, COLORS.constVel];
          for (let hh = 0; hh < ds.H; hh++) {
            for (let m = 0; m < 3; m++) { flat.push(vals[m][hh]); cols.push(palette[m]); labels.push(m === 1 ? `+${((hh + 1) * ds.dt).toFixed(2)}s` : ""); }
            if (hh < ds.H - 1) { flat.push(0); cols.push("transparent"); labels.push(""); }
          }
          drawBars(cv, flat, { color: (j) => cols[j], lo: 0, labels, yFmt: (x) => `${x.toFixed(1)}` });
        };
        requestAnimationFrame(() => grouped(r.querySelector('[data-cv="test"]')!, [ts.pca_lstm, ts.persistence, ts.constant_velocity]));
        r.querySelector('[data-live="tbl"]')!.innerHTML = `<tr><th>horizonte</th>${[1, 2, 3, 4].map((hh) => `<th>+${(hh * ds.dt).toFixed(2)} s</th>`).join("")}</tr>` +
          (["pca_lstm", "persistence", "constant_velocity"] as const).map((key, m) => `<tr><td><i class="sq" style="background:${[COLORS.ai, COLORS.persistence, COLORS.constVel][m]}"></i>${["PCA-LSTM", "Persistencia", "Vel. constante"][m]}</td>${ts[key].map((x, j) => `<td>${x.toFixed(3)} <small class="muted">(${meta.metrics.models[key].rmse[j].toFixed(3)})</small></td>`).join("")}</tr>`).join("") +
          `<tr><td colspan="5" class="muted">valor replicado (entre paréntesis: <code>metrics.json</code> del artefacto) · mm</td></tr>`;
        v.update = (_fs, tr, changed) => {
          if (!tr || !changed || !tr.truth) return;
          const R = tr.truth.rmse;
          const ok = tr.truth.available.every(Boolean);
          r.querySelector('[data-live="cap"]')!.innerHTML = `Esta ventana (cuadro ${tr.frame}, ${SPLIT_LABEL[tr.split] ?? tr.split})${ok ? "" : " · parte del futuro está fuera de la grabación"}`;
          const val = (key: string): number[] => (R[key] ?? []).map((x) => (x === null ? 0 : x));
          grouped(r.querySelector('[data-cv="live"]')!, [val("pca_lstm"), val("persistence"), val("constant_velocity")]);
        };
        break;
      }
      case 8: {
        r.innerHTML = `
          <p class="lead">La animación usa el movimiento medido (4D-RM) con interpolación temporal C¹, de la que salen velocidades analíticas;
          el volumen y el flujo se obtienen de la superficie cerrada. Encima corre una capa elástica interactiva (solo visual).</p>
          <div class="eq">${tex(`x(t) = \\sum_{j=-1}^{2} w_j(\\tau)\\,x_{k+j},\\qquad v(t) = \\frac{1}{\\Delta t}\\sum_{j=-1}^{2} w'_j(\\tau)\\,x_{k+j}\\qquad (\\text{Catmull–Rom},\\ \\tau = t/\\Delta t - k)`)}</div>
          <div class="eq live" data-live="cr"></div>
          <div class="eq">${tex(`V = \\frac16\\sum_{f} x_{f,1}\\cdot\\big(x_{f,2}\\times x_{f,3}\\big),\\qquad Q = \\frac{dV}{dt},\\qquad \\varepsilon_A = \\frac{A}{A_0} - 1`)}</div>
          <div class="eq live" data-live="vol"></div>
          <h4>Capa de tejido blando (interactiva)</h4>
          <div class="eq">${tex(`\\ddot{\\delta}_i = -k\\,\\delta_i - c\\,\\dot{\\delta}_i + \\kappa\\,\\frac{1}{|N_i|}\\sum_{j\\in N_i}(\\delta_j - \\delta_i) + g_i,\\qquad x^{\\text{render}}_i = x_i(t) + \\delta_i`)}</div>
          <div class="sliders">
            <label class="field"><span>Anclaje k = <b data-v="stiffness"></b> s⁻²</span><input type="range" min="5" max="300" step="1" data-k="stiffness"/></label>
            <label class="field"><span>Amortiguamiento c = <b data-v="damping"></b> s⁻¹</span><input type="range" min="0.5" max="40" step="0.5" data-k="damping"/></label>
            <label class="field"><span>Acoplamiento de membrana κ = <b data-v="coupling"></b> s⁻²</span><input type="range" min="0" max="600" step="5" data-k="coupling"/></label>
          </div>
          <div class="eq live" data-live="osc"></div>
          <p class="hint">${icon("hand", 16)} <b>Shift + arrastrar</b> sobre un pulmón para estirar el tejido · <b>doble clic</b> para un golpecito.
          La capa no altera los datos, el corte ni la predicción.</p>`;
        r.querySelectorAll<HTMLInputElement>("[data-k]").forEach((inp) => {
          const key = inp.dataset.k as "stiffness" | "damping" | "coupling";
          inp.value = String(store.s[key]);
          inp.addEventListener("input", () => store.set({ [key]: Number(inp.value) } as never));
        });
        const w = new Float64Array(4), dw = new Float64Array(4);
        v.update = (fs) => {
          const tau = fs.f - Math.floor(fs.f);
          crWeights(tau, w, dw);
          r.querySelector('[data-live="cr"]')!.innerHTML = tex(`\\tau = ${n(tau, 3)}:\\quad w = ${vec(w, 3)},\\quad w' = ${vec(dw, 3)}`);
          const phase = fs.flowL > 15 ? "\\text{inspiración}" : fs.flowL < -15 ? "\\text{espiración}" : "\\text{pausa}";
          r.querySelector('[data-live="vol"]')!.innerHTML = tex(`V_{\\text{izq}} = ${n(fs.volumeL, 0)}\\ \\text{ml},\\quad V_{\\text{der}} = ${n(fs.volumeR, 0)}\\ \\text{ml},\\quad Q_{\\text{izq}} = ${fs.flowL >= 0 ? "+" : ""}${n(fs.flowL, 0)}\\ \\text{ml/s}\\ (${phase})`);
          const s = store.s;
          for (const key of ["stiffness", "damping", "coupling"] as const) {
            const b = r.querySelector(`[data-v="${key}"]`); if (b) b.textContent = String(s[key]);
          }
          const w0 = Math.sqrt(s.stiffness), zeta = s.damping / (2 * w0);
          const regime = zeta < 1 ? "\\text{subamortiguado}" : zeta > 1 ? "\\text{sobreamortiguado}" : "\\text{crítico}";
          r.querySelector('[data-live="osc"]')!.innerHTML = tex(`\\omega_0 = \\sqrt{k} = ${n(w0, 2)}\\ \\text{rad/s}\\ (f_0 = ${n(w0 / (2 * Math.PI), 2)}\\ \\text{Hz}),\\qquad \\zeta = \\frac{c}{2\\sqrt{k}} = ${n(zeta, 2)}\\ (${regime})`);
        };
        break;
      }
    }
  }
}

function drawGelu(canvas: HTMLCanvasElement, pre: Float32Array): void {
  const dpr = Math.min(devicePixelRatio, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  let lo = -3, hi = 3;
  for (const a of pre) { lo = Math.min(lo, a); hi = Math.max(hi, a); }
  lo = Math.floor(lo); hi = Math.ceil(hi);
  const erf = (x: number): number => { // Abramowitz–Stegun 7.1.26
    const s = Math.sign(x), t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  };
  const gelu = (x: number): number => 0.5 * x * (1 + erf(x / Math.SQRT2));
  const yLo = gelu(-0.75) - 0.3, yHi = gelu(hi) + 0.3;
  const X = (x: number): number => 30 + ((x - lo) / (hi - lo)) * (w - 40);
  const Y = (y: number): number => 8 + (1 - (y - yLo) / (yHi - yLo)) * (h - 24);
  g.strokeStyle = COLORS.grid; g.lineWidth = 1;
  g.beginPath(); g.moveTo(X(lo), Y(0)); g.lineTo(X(hi), Y(0)); g.moveTo(X(0), Y(yLo)); g.lineTo(X(0), Y(yHi)); g.stroke();
  g.fillStyle = COLORS.text2; g.font = "500 10px Inter Variable, system-ui"; g.textAlign = "center"; g.textBaseline = "top";
  for (let x = lo; x <= hi; x++) g.fillText(`${x}`, X(x), h - 14);
  g.strokeStyle = COLORS.observed; g.lineWidth = 1.6; g.beginPath();
  for (let i = 0; i <= 200; i++) { const x = lo + ((hi - lo) * i) / 200; if (i) g.lineTo(X(x), Y(gelu(x))); else g.moveTo(X(x), Y(gelu(x))); }
  g.stroke();
  g.fillStyle = COLORS.ai;
  g.globalAlpha = 0.85;
  for (const a of pre) { g.beginPath(); g.arc(X(a), Y(gelu(a)), 3, 0, Math.PI * 2); g.fill(); }
  g.globalAlpha = 1;
}
