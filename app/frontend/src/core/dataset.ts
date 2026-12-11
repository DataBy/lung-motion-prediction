// Observed sequences, PCA basis and replayed model forecasts, with smooth temporal sampling.
import type { Meta } from "./api";

export type Split = "train" | "val" | "test" | "purge";

/** Uniform Catmull-Rom weights (C1 in time) and their derivative with respect to t. */
export function crWeights(t: number, w: Float64Array, dw?: Float64Array): void {
  const t2 = t * t, t3 = t2 * t;
  w[0] = 0.5 * (-t3 + 2 * t2 - t);
  w[1] = 0.5 * (3 * t3 - 5 * t2 + 2);
  w[2] = 0.5 * (-3 * t3 + 4 * t2 + t);
  w[3] = 0.5 * (t3 - t2);
  if (dw) {
    dw[0] = 0.5 * (-3 * t2 + 4 * t - 1);
    dw[1] = 0.5 * (9 * t2 - 10 * t);
    dw[2] = 0.5 * (-9 * t2 + 8 * t + 1);
    dw[3] = 0.5 * (3 * t2 - 2 * t);
  }
}

export class Dataset {
  readonly T: number; readonly dt: number; readonly H: number; readonly K: number; readonly Tin: number;
  readonly N: number; readonly Ns: number; readonly Nr: number; readonly Nrs: number;
  readonly refLeft: Float32Array;   // PCA mean shape μ (the model's reference geometry)
  readonly refRight: Float32Array;  // temporal mean of the contralateral lung
  readonly center: [number, number, number];
  readonly bboxMin: [number, number, number];
  readonly bboxMax: [number, number, number];
  private readonly w = new Float64Array(4);
  private readonly dw = new Float64Array(4);
  private readonly predCache = new Map<number, Float32Array>();

  constructor(
    readonly meta: Meta,
    readonly left: Float32Array, readonly right: Float32Array,
    readonly leftFaces: Uint32Array, readonly rightFaces: Uint32Array,
    readonly mean: Float32Array, readonly comps: Float32Array,
    readonly coeffs: Float32Array, readonly predDc: Float32Array,
    readonly errors: Float32Array, readonly vde: Float32Array, readonly signals: Float32Array,
  ) {
    this.T = meta.n_frames; this.dt = meta.time_step_s; this.H = meta.prediction_steps;
    this.K = meta.n_components; this.Tin = meta.input_steps;
    this.N = meta.n_vertices; this.Ns = meta.n_surface_points;
    this.Nr = meta.assets.right.n_vertices; this.Nrs = meta.assets.right.n_surface_points;
    this.refLeft = mean;
    const rr = new Float64Array(this.Nr * 3);
    for (let t = 0; t < this.T; t++) {
      const o = t * this.Nr * 3;
      for (let i = 0; i < rr.length; i++) rr[i] += right[o + i];
    }
    this.refRight = Float32Array.from(rr, (v) => v / this.T);
    const mn: [number, number, number] = [Infinity, Infinity, Infinity];
    const mx: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (const arr of [this.refLeft, this.refRight]) {
      for (let i = 0; i < arr.length; i += 3) for (let a = 0; a < 3; a++) {
        mn[a] = Math.min(mn[a], arr[i + a]); mx[a] = Math.max(mx[a], arr[i + a]);
      }
    }
    this.bboxMin = mn; this.bboxMax = mx;
    this.center = [0, 1, 2].map((a) => 0.5 * (mn[a] + mx[a])) as [number, number, number];
  }

  get duration(): number { return (this.T - 1) * this.dt; }

  splitOf(frame: number): Split {
    const s = this.meta.assets.split;
    for (const part of ["test", "train", "val"] as const) {
      if (s[part].some(([a, b]) => frame >= a && frame < b)) return part;
    }
    return "purge";
  }

  /** Catmull-Rom sample of a (T, n, 3) sequence at fractional frame f; optional velocity in mm/s. */
  sample(seq: Float32Array, n: number, f: number, out: Float32Array, vel?: Float32Array): void {
    const T = this.T;
    const fc = Math.min(Math.max(f, 0), T - 1);
    const k = Math.min(Math.floor(fc), T - 2);
    const t = fc - k;
    crWeights(t, this.w, vel ? this.dw : undefined);
    const idx = [Math.max(k - 1, 0), k, k + 1, Math.min(k + 2, T - 1)];
    const stride = n * 3;
    const o0 = idx[0] * stride, o1 = idx[1] * stride, o2 = idx[2] * stride, o3 = idx[3] * stride;
    const [w0, w1, w2, w3] = this.w;
    for (let i = 0; i < stride; i++) {
      out[i] = w0 * seq[o0 + i] + w1 * seq[o1 + i] + w2 * seq[o2 + i] + w3 * seq[o3 + i];
    }
    if (vel) {
      const [d0, d1, d2, d3] = this.dw;
      const s = 1 / this.dt;
      for (let i = 0; i < stride; i++) {
        vel[i] = s * (d0 * seq[o0 + i] + d1 * seq[o1 + i] + d2 * seq[o2 + i] + d3 * seq[o3 + i]);
      }
    }
  }

  frameView(seq: Float32Array, n: number, k: number): Float32Array {
    return seq.subarray(k * n * 3, (k + 1) * n * 3);
  }

  hasPrediction(k: number): boolean { return k >= this.Tin - 1 && k < this.T; }

  /** Δc (physical PCA coefficient deltas) of the forecast made at frame k for step h (1..H). */
  deltaCoeffs(k: number, h: number): Float32Array {
    const o = (k * this.H + (h - 1)) * this.K;
    return this.predDc.subarray(o, o + this.K);
  }

  /** Forecast made at integer frame k for frame k+h:  X̂ = X_k + (Δc W) reshaped. */
  predicted(k: number, h: number): Float32Array {
    const kk = Math.min(Math.max(k, this.Tin - 1), this.T - 1);
    const key = kk * 8 + h;
    const hit = this.predCache.get(key);
    if (hit) return hit;
    const out = new Float32Array(this.N * 3);
    out.set(this.frameView(this.left, this.N, kk));
    const dc = this.deltaCoeffs(kk, h);
    const D = this.N * 3;
    for (let m = 0; m < this.K; m++) {
      const a = dc[m];
      const row = m * D;
      for (let i = 0; i < D; i++) out[i] += a * this.comps[row + i];
    }
    if (this.predCache.size > 24) this.predCache.delete(this.predCache.keys().next().value as number);
    this.predCache.set(key, out);
    return out;
  }

  /** Smoothly varying forecast: Catmull-Rom across the forecasts issued at neighbouring frames. */
  predictedSmooth(f: number, h: number, out: Float32Array): void {
    const lo = this.Tin - 1;
    const fc = Math.min(Math.max(f, lo), this.T - 1);
    const k = Math.min(Math.floor(fc), this.T - 2);
    crWeights(fc - k, this.w);
    const ps = [Math.max(k - 1, lo), k, k + 1, Math.min(k + 2, this.T - 1)].map((kk) => this.predicted(kk, h));
    const [w0, w1, w2, w3] = this.w;
    for (let i = 0; i < out.length; i++) out[i] = w0 * ps[0][i] + w1 * ps[1][i] + w2 * ps[2][i] + w3 * ps[3][i];
  }

  /** PCA reconstruction μ + Σ a_m w_m for arbitrary coefficients. */
  reconstruct(c: ArrayLike<number>, out: Float32Array): void {
    out.set(this.mean);
    const D = this.N * 3;
    for (let m = 0; m < c.length; m++) {
      const a = c[m];
      if (!a) continue;
      const row = m * D;
      for (let i = 0; i < D; i++) out[i] += a * this.comps[row + i];
    }
  }

  signal(idx: number, frame: number): number { return this.signals[frame * 5 + idx]; }

  /** Fractional-frame linear interpolation of a per-frame signal column. */
  signalAt(idx: number, f: number): number {
    const fc = Math.min(Math.max(f, 0), this.T - 1);
    const k = Math.min(Math.floor(fc), this.T - 2);
    const t = fc - k;
    return (1 - t) * this.signal(idx, k) + t * this.signal(idx, k + 1);
  }

  error(k: number, h: number, model: 0 | 1 | 2): number { return this.errors[(k * this.H + h - 1) * 3 + model]; }
}
