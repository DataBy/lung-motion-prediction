// Chart helpers: uPlot line charts with the app's chart chrome, plus canvas heatmaps and bars.
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { COLORS } from "./theme";

export interface LineSeries { label: string; color: string; width?: number; dash?: number[]; points?: boolean; alpha?: number }

const FONT = "500 10px Inter Variable, system-ui, sans-serif";

export function lineChart(el: HTMLElement, series: LineSeries[], opts: {
  height: number; yLabel?: string; xLabel?: string; nowLine?: () => number | null; yRange?: [number, number] | null;
  xFmt?: (v: number) => string;
}): uPlot {
  const axis = (label?: string): uPlot.Axis => ({
    stroke: COLORS.text2, font: FONT, labelFont: FONT, label, labelSize: label ? 14 : 0, size: 40,
    grid: { stroke: COLORS.grid, width: 1 }, ticks: { stroke: COLORS.axis, width: 1, size: 3 },
  });
  const o: uPlot.Options = {
    width: Math.max(100, el.clientWidth), height: opts.height,
    scales: { x: { time: false }, y: opts.yRange ? { range: () => opts.yRange as [number, number] } : { auto: true } },
    axes: [{ ...axis(opts.xLabel), size: opts.xLabel ? 32 : 22, values: opts.xFmt ? (_u, vals) => vals.map((v) => opts.xFmt!(v)) : undefined },
           { ...axis(opts.yLabel), size: 46 }],
    series: [{}, ...series.map((s) => ({
      label: s.label, stroke: s.alpha !== undefined ? COLORS.alpha(s.color, s.alpha) : s.color, width: s.width ?? 1.6,
      dash: s.dash, points: { show: s.points ?? false, size: 5, fill: s.color }, spanGaps: false,
    }))],
    legend: { show: false },
    cursor: { drag: { x: false, y: false, setScale: false }, points: { size: 6 } },
    padding: [8, 8, 0, 0],
    hooks: opts.nowLine ? {
      draw: [(u: uPlot) => {
        const t = opts.nowLine!();
        if (t === null) return;
        const x = Math.round(u.valToPos(t, "x", true));
        const { top, height } = u.bbox;
        u.ctx.save();
        u.ctx.fillStyle = "rgba(232,235,239,0.55)";
        u.ctx.fillRect(x, top, Math.max(1, devicePixelRatio), height);
        u.ctx.restore();
      }],
    } : undefined,
  };
  const data: uPlot.AlignedData = [[], ...series.map(() => [])];
  const u = new uPlot(o, data, el);
  new ResizeObserver(() => { if (el.clientWidth > 0) u.setSize({ width: el.clientWidth, height: opts.height }); }).observe(el);
  return u;
}

/** Heatmap of a row-major (rows × cols) matrix; diverging around 0 or sequential on [lo, hi]. */
export function drawHeatmap(canvas: HTMLCanvasElement, data: ArrayLike<number>, rows: number, cols: number, o: {
  diverging?: boolean; lo?: number; hi?: number; transpose?: boolean;
} = {}): void {
  const R = o.transpose ? cols : rows, C = o.transpose ? rows : cols;
  const dpr = Math.min(devicePixelRatio, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = COLORS.surface; g.fillRect(0, 0, w, h);
  let lo = o.lo, hi = o.hi;
  if (lo === undefined || hi === undefined) {
    let m = 0;
    for (let i = 0; i < data.length; i++) m = Math.max(m, Math.abs(data[i]));
    lo = o.diverging ? -m : 0; hi = m || 1;
  }
  const cw = w / C, ch = h / R, gap = cw > 5 && ch > 5 ? 1 : 0;
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const v = o.transpose ? data[c * cols + r] : data[r * cols + c];
    g.fillStyle = o.diverging ? COLORS.diverge(v / Math.max(Math.abs(lo), Math.abs(hi))) : COLORS.ramp((v - lo) / (hi - lo || 1));
    g.fillRect(c * cw, r * ch, Math.max(0.5, cw - gap), Math.max(0.5, ch - gap));
  }
}

/** Vertical bars on a shared baseline (4px rounded data-ends, 2px gaps). */
export function drawBars(canvas: HTMLCanvasElement, values: number[], o: {
  color: string | ((i: number) => string); lo?: number; hi?: number; labels?: string[]; highlight?: number; line?: number[];
  lineColor?: string; yFmt?: (v: number) => string;
}): void {
  const dpr = Math.min(devicePixelRatio, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const padB = o.labels ? 16 : 4, padL = 34, padT = 6;
  const lo = o.lo ?? Math.min(0, ...values), hi = o.hi ?? Math.max(...values, ...(o.line ?? []));
  const y = (v: number): number => padT + (1 - (v - lo) / (hi - lo || 1)) * (h - padT - padB);
  g.strokeStyle = COLORS.grid; g.fillStyle = COLORS.text2; g.font = FONT; g.textAlign = "right"; g.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    g.beginPath(); g.moveTo(padL, Math.round(y(v)) + 0.5); g.lineTo(w, Math.round(y(v)) + 0.5); g.stroke();
    g.fillText(o.yFmt ? o.yFmt(v) : v.toFixed(2), padL - 4, y(v));
  }
  const n = values.length, bw = (w - padL) / n;
  for (let i = 0; i < n; i++) {
    const x = padL + i * bw + 1, bwi = Math.max(1, bw - 2);
    const y0 = y(Math.max(lo, 0)), y1 = y(values[i]);
    g.fillStyle = typeof o.color === "function" ? o.color(i) : o.color;
    g.globalAlpha = o.highlight === undefined || o.highlight === i ? 1 : 0.55;
    const top = Math.min(y0, y1), hh = Math.abs(y1 - y0);
    roundRect(g, x, top, bwi, Math.max(1, hh), values[i] >= 0 ? [Math.min(4, bwi / 2), Math.min(4, bwi / 2), 0, 0] : [0, 0, Math.min(4, bwi / 2), Math.min(4, bwi / 2)]);
    g.fill();
    g.globalAlpha = 1;
    if (o.labels && (n <= 20 || i % Math.ceil(n / 16) === 0)) {
      g.fillStyle = COLORS.text2; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText(o.labels[i], x + bwi / 2, h - padB + 3);
    }
  }
  if (o.line) {
    g.strokeStyle = o.lineColor ?? COLORS.observed; g.lineWidth = 1.6; g.beginPath();
    o.line.forEach((v, i) => { const xx = padL + (i + 0.5) * bw; if (i) g.lineTo(xx, y(v)); else g.moveTo(xx, y(v)); });
    g.stroke();
    g.fillStyle = o.lineColor ?? COLORS.observed;
    o.line.forEach((v, i) => { g.beginPath(); g.arc(padL + (i + 0.5) * bw, y(v), 2.4, 0, Math.PI * 2); g.fill(); });
  }
}

function roundRect(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number[]): void {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
}
