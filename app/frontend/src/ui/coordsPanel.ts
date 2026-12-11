// Coordinates of the slice: a live table (now · displacement · forecast · error) and time charts.
import type uPlot from "uplot";
import type { Dataset } from "../core/dataset";
import type { Engine, FrameState } from "../core/engine";
import { store } from "../core/store";
import { fromPlane, type Contour, type V3 } from "../geometry/slicer";
import { lineChart } from "./charts";
import { COLORS } from "./theme";
import { icon } from "./icons";

const WINDOW_S = 14;   // past seconds shown
const AHEAD_S = 4;     // future seconds shown (the recording continues; the forecast reaches +1.78 s)

const EXTREME_NAMES: Record<string, [string, string, string, string]> = {
  coronal: ["Borde medial", "Borde lateral", "Borde inferior", "Borde superior"],
  axial: ["Borde medial", "Borde lateral", "Borde y mín.", "Borde y máx."],
  sagittal: ["Borde y mín.", "Borde y máx.", "Borde inferior", "Borde superior"],
  oblique: ["Borde u mín.", "Borde u máx.", "Borde v mín.", "Borde v máx."],
};

const AXES_UV: Record<string, [string, string]> = { axial: ["x", "y"], coronal: ["x", "z"], sagittal: ["y", "z"], oblique: ["u", "v"] };

export class CoordsPanel {
  private readonly table: HTMLTableSectionElement;
  private readonly charts: uPlot[] = [];
  private readonly areaChart: uPlot;
  private readonly caption: HTMLElement;

  constructor(root: HTMLElement, private readonly ds: Dataset, private readonly engine: Engine) {
    root.innerHTML = `
      <header class="panel-head">
        <div class="panel-title">${icon("target", 16)}<span>Coordenadas</span><small class="muted">mm · sistema de la RM</small></div>
        <div class="legend-inline">
          <span><i class="ln" style="border-color:${COLORS.observed}"></i>Real</span>
          <span><i class="ln dash" style="border-color:${COLORS.ai}"></i>IA</span>
        </div>
      </header>
      <div class="table-wrap">
        <table class="coords mono">
          <thead><tr><th>Punto</th><th>x</th><th>y</th><th>z</th><th title="Distancia a la posición en la forma media μ">|Δ| μ</th>
            <th class="ai">x̂</th><th class="ai">ŷ</th><th class="ai">ẑ</th><th title="Distancia entre la predicción y lo observado en t+h">error</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
      <p class="caption muted"></p>
      <div class="mini-charts">
        <div class="mini"><div class="mini-label">Objetivo · x (mm)</div><div class="chart" data-c="0"></div></div>
        <div class="mini"><div class="mini-label">Objetivo · y (mm)</div><div class="chart" data-c="1"></div></div>
        <div class="mini"><div class="mini-label">Objetivo · z (mm) — eje cráneo-caudal</div><div class="chart" data-c="2"></div></div>
        <div class="mini"><div class="mini-label">Área del corte (cm²)</div><div class="chart" data-c="area"></div></div>
      </div>`;
    this.table = root.querySelector("tbody")!;
    this.caption = root.querySelector(".caption")!;
    const now = (): number => store.s.frame * ds.dt;
    for (let a = 0; a < 3; a++) {
      this.charts.push(lineChart(root.querySelector(`[data-c="${a}"]`)!, [
        { label: "Real", color: COLORS.observed, width: 1.5 },
        { label: "Real (después de ahora)", color: COLORS.observed, width: 1, alpha: 0.35 },
        { label: "Predicción IA", color: COLORS.ai, width: 1.8, dash: [6, 4] },
      ], { height: 74, nowLine: now, xFmt: (v) => `${v.toFixed(0)}s` }));
    }
    this.areaChart = lineChart(root.querySelector('[data-c="area"]')!, [
      { label: "Real", color: COLORS.observed, width: 1.5 },
      { label: "Real (después de ahora)", color: COLORS.observed, width: 1, alpha: 0.35 },
      { label: "Predicción IA", color: COLORS.ai, width: 1.8, dash: [6, 4] },
    ], { height: 84, nowLine: now, xFmt: (v) => `${v.toFixed(0)}s` });
  }

  update(fs: FrameState): void {
    this.updateTable(fs);
    this.updateCharts(fs);
  }

  private updateTable(fs: FrameState): void {
    const s = store.s;
    const fmt = (v: number | undefined | null, d = 1): string => (v === undefined || v === null || !Number.isFinite(v) ? "—" : v.toFixed(d));
    // Distance used for |Δ| and error: Euclidean for material points / centroid; along the defining axis for
    // contour extremes (an extreme can slide tens of mm along a flat edge without the boundary moving).
    type Metric = (a: V3, b: V3) => number;
    const euclid: Metric = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const along = (ax: V3): Metric => (a, b) => Math.abs((a[0] - b[0]) * ax[0] + (a[1] - b[1]) * ax[1] + (a[2] - b[2]) * ax[2]);
    const row = (name: string, cls: string, cur: V3 | null, refP: V3 | null, pred: V3 | null, truth: V3 | null, title = "", metric: Metric = euclid): string => {
      const disp = cur && refP ? metric(cur, refP) : NaN;
      const err = pred && truth ? metric(pred, truth) : NaN;
      return `<tr class="${cls}" title="${title}"><td>${name}</td><td>${fmt(cur?.[0])}</td><td>${fmt(cur?.[1])}</td><td>${fmt(cur?.[2])}</td>
        <td>${fmt(disp)}</td><td class="ai">${fmt(pred?.[0])}</td><td class="ai">${fmt(pred?.[1])}</td><td class="ai">${fmt(pred?.[2])}</td>
        <td class="${Number.isFinite(err) ? (err > 3 ? "warn" : "") : ""}">${fmt(err, 2)}</td></tr>`;
    };
    const P = fs.plane;
    const c3 = (c: Contour | null): V3 | null => (c && c.area > 0 ? fromPlane(P, c.cu, c.cv) : null);
    const ext = (c: Contour | null, i: number): V3 | null => {
      if (!c?.extremes) return null;
      const e = [c.extremes.uMin, c.extremes.uMax, c.extremes.vMin, c.extremes.vMax][i];
      return fromPlane(P, e[0], e[1]);
    };
    const futureOK = s.ghost !== "off";
    const rows: string[] = [];
    const T = fs.target;
    if (T) rows.push(row("◆ Objetivo", "target", T.pos, T.ref, T.pred, T.truthFuture, "Punto material seguido con interpolación MLS"));
    rows.push(row("Centroide", "", c3(fs.contour), c3(fs.contourRef), futureOK ? c3(fs.contourPred) : null, futureOK ? c3(fs.contourTruthFuture) : null,
      "Centroide del área de la sección (no es un punto material)"));
    const names = EXTREME_NAMES[s.orient];
    for (let i = 0; i < 4; i++) {
      const axis = AXES_UV[s.orient][i < 2 ? 0 : 1];
      rows.push(row(names[i], "edge", ext(fs.contour, i), ext(fs.contourRef, i), futureOK ? ext(fs.contourPred, i) : null,
        futureOK ? ext(fs.contourTruthFuture, i) : null,
        `Punto extremo del contorno. |Δ| y error se miden a lo largo de ${axis} (el punto puede deslizarse por un borde plano)`,
        along(i < 2 ? P.e1 : P.e2)));
    }
    this.table.innerHTML = rows.join("");
    const h = s.horizon * this.ds.dt;
    this.caption.textContent = s.ghost === "compare"
      ? `Columnas IA: predicción para ahora emitida hace ${h.toFixed(2)} s; error frente a lo observado ahora.`
      : `Columnas IA: predicción para t + ${h.toFixed(2)} s; error frente a lo que realmente ocurrió en ese instante (datos grabados).`;
    this.caption.textContent += " En los bordes, |Δ| y error se miden a lo largo de su eje.";
  }

  private updateCharts(fs: FrameState): void {
    const { ds, engine } = this;
    const h = store.s.horizon;
    const k1 = Math.min(ds.T - 1, Math.ceil(fs.f + AHEAD_S / ds.dt));
    const k0 = Math.max(0, Math.floor(fs.f - WINDOW_S / ds.dt));
    const xs: number[] = [];
    for (let k = k0; k <= k1; k++) xs.push(k * ds.dt);
    const T = fs.target;
    for (let a = 0; a < 3; a++) {
      const past: (number | null)[] = [], fut: (number | null)[] = [], pred: (number | null)[] = [];
      for (let k = k0; k <= k1; k++) {
        const v = T ? T.obs[3 * k + a] : null;
        past.push(k <= fs.f ? v : null);
        fut.push(k >= Math.floor(fs.f) ? v : null);
        // Forecast issued at k−h for frame k; only forecasts already issued by "now" are shown.
        const pv = T ? T.predSeries[h - 1][3 * k + a] : NaN;
        pred.push(T && Number.isFinite(pv) && k - h <= fs.f ? pv : null);
      }
      this.charts[a].batch(() => {
        this.charts[a].setData([xs, past, fut, pred] as uPlot.AlignedData, true);
        this.charts[a].setScale("x", { min: xs[0], max: xs[xs.length - 1] });
      });
    }
    // Slice area (observed for every frame; forecasts recomputed on demand, cached per plane).
    const past: (number | null)[] = [], fut: (number | null)[] = [], pred: (number | null)[] = [];
    for (let k = k0; k <= k1; k++) {
      const a = engine.series.area[k] / 100;
      past.push(k <= fs.f ? a : null);
      fut.push(k >= Math.floor(fs.f) ? a : null);
      const p = k - h <= fs.f ? engine.predictedSliceAt(k - h, h) : null;
      pred.push(p ? p[0] / 100 : null);
    }
    this.areaChart.batch(() => {
      this.areaChart.setData([xs, past, fut, pred] as uPlot.AlignedData, true);
      this.areaChart.setScale("x", { min: xs[0], max: xs[xs.length - 1] });
    });
  }
}
