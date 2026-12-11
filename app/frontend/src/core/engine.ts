// Per-frame computation: everything the views draw is derived here from the data and the state.
import { Dataset, crWeights, type Split } from "./dataset";
import { store, type AppState } from "./store";
import { MeshSlicer, makePlane, insideLoops, fromPlane, toPlane, diceCoefficient, type Contour, type Plane, type V3 } from "../geometry/slicer";
import { buildStencil, evalStencil, forecastBasis, pullBack, type Stencil } from "../geometry/field";

export interface TargetState {
  ref: V3;
  pos: V3;                 // current position (observed motion, MLS-interpolated)
  disp: V3;                // pos − ref
  pred: V3 | null;         // forecast for time f + h (issued at f)
  truthFuture: V3 | null;  // observed position at f + h
  err: number | null;      // |pred − truthFuture|
  obs: Float32Array;       // (T, 3) whole observed trajectory
  predSeries: Float32Array[]; // per horizon h: (T, 3) forecast for frame k+h issued at k (NaN where undefined)
  B: Float32Array;         // forecast basis (K × 3)
  stencil: Stencil;
}

export interface MaterialSlice {
  ref2: Float32Array;      // (M, 2) reference (u, v) of each material point
  cur3: Float32Array;      // (M, 3) current position in data coordinates
  cur2: Float32Array;      // (M, 3) current (u, v, w) in plane coordinates
  tris: Uint32Array;       // triangulation of the sample grid (cells fully inside)
  stencils: Stencil[];
}

export interface FrameState {
  f: number; k: number; time: number; split: Split;
  left: Float32Array; leftVel: Float32Array; right: Float32Array; rightVel: Float32Array;
  ghost: Float32Array | null; ghostFrame: number; ghostTruth: Float32Array | null;
  leftScalar: Float32Array | null; rightScalar: Float32Array | null; ghostScalar: Float32Array | null;
  scalarRange: [number, number]; scalarDiverging: boolean; scalarLabel: string;
  plane: Plane; planeVersion: number;
  contour: Contour; contourRight: Contour; contourRef: Contour;
  contourPred: Contour | null; contourTruthFuture: Contour | null; dice: number | null;
  target: TargetState | null;
  material: MaterialSlice | null;
  volumeL: number; volumeR: number; flowL: number; flowR: number; domeSI: number;
  modeAmp: number;
}

const SCALAR_LABEL: Record<AppState["colorMode"], string> = {
  tissue: "", displacement: "|u| desplazamiento (mm)", velocity: "v_z velocidad cráneo-caudal (mm/s)",
  strain: "ε_A deformación de área (%)", error: "|x̂ − x| error de predicción (mm)",
};

export class Engine {
  readonly fs: FrameState;
  private readonly slicerL: MeshSlicer;
  private readonly slicerR: MeshSlicer;
  private planeKey = "";
  private planeVersion = 0;
  private targetKey = "";
  private readonly scratchPred: Float32Array;
  private readonly faceArea0L: Float64Array;
  private readonly faceArea0R: Float64Array;
  private readonly vfL: { ptr: Uint32Array; idx: Uint32Array };
  private readonly vfR: { ptr: Uint32Array; idx: Uint32Array };
  /** Observed slice area and centroid for every frame (recomputed when the plane moves). */
  series: { area: Float32Array; cu: Float32Array; cv: Float32Array; version: number };
  private readonly predAreaCache = new Map<number, [number, number, number]>();
  private modePhase = 0;

  constructor(readonly ds: Dataset) {
    const s = store.s;
    this.slicerL = new MeshSlicer(ds.leftFaces, ds.Ns);
    this.slicerR = new MeshSlicer(ds.rightFaces, ds.Nrs);
    this.scratchPred = new Float32Array(ds.N * 3);
    this.faceArea0L = faceAreas(ds.refLeft, ds.leftFaces);
    this.faceArea0R = faceAreas(ds.refRight, ds.rightFaces);
    this.vfL = vertexFaces(ds.leftFaces, ds.Ns);
    this.vfR = vertexFaces(ds.rightFaces, ds.Nrs);
    const plane = makePlane(s.orient, ds.center, s.offset, s.tiltA, s.tiltB);
    const empty = this.slicerL.slice(ds.refLeft, plane);
    this.fs = {
      f: s.frame, k: Math.floor(s.frame), time: 0, split: "test",
      left: new Float32Array(ds.N * 3), leftVel: new Float32Array(ds.N * 3),
      right: new Float32Array(ds.Nr * 3), rightVel: new Float32Array(ds.Nr * 3),
      ghost: new Float32Array(ds.N * 3), ghostFrame: 0, ghostTruth: new Float32Array(ds.N * 3),
      leftScalar: new Float32Array(ds.Ns), rightScalar: new Float32Array(ds.Nrs), ghostScalar: new Float32Array(ds.Ns),
      scalarRange: [0, 1], scalarDiverging: false, scalarLabel: "",
      plane, planeVersion: 0, contour: empty, contourRight: empty, contourRef: empty,
      contourPred: null, contourTruthFuture: null, dice: null,
      target: null, material: null, volumeL: 0, volumeR: 0, flowL: 0, flowR: 0, domeSI: 0, modeAmp: 0,
    };
    this.series = { area: new Float32Array(ds.T), cu: new Float32Array(ds.T), cv: new Float32Array(ds.T), version: -1 };
    if (!s.targetRef) store.set({ targetRef: this.defaultTarget() });
  }

  /** A material point in the lower lobe, near the diaphragm (largest motion), inside the lung. */
  private defaultTarget(): V3 {
    const { ds } = this;
    const ref = ds.refLeft;
    let zmin = Infinity, zmax = -Infinity;
    for (let i = 0; i < ds.N; i++) { zmin = Math.min(zmin, ref[3 * i + 2]); zmax = Math.max(zmax, ref[3 * i + 2]); }
    const zTarget = zmin + 0.3 * (zmax - zmin);
    const c = [0, 0, 0]; let n = 0;
    for (let i = ds.Ns; i < ds.N; i++) {
      if (Math.abs(ref[3 * i + 2] - zTarget) < 15) { c[0] += ref[3 * i]; c[1] += ref[3 * i + 1]; c[2] += ref[3 * i + 2]; n++; }
    }
    return n ? [c[0] / n, c[1] / n, c[2] / n] : [ds.center[0] + 50, ds.center[1], zTarget];
  }

  /** Re-anchor the target at a point given in the *current* configuration (e.g. a click in the slice). */
  placeTargetAtCurrent(x: V3): void {
    const X = pullBack(x, this.ds.refLeft, this.fs.left, this.ds.N);
    store.set({ targetRef: X });
  }

  planeCoordinate(): { axis: string; value: number } {
    const p = this.fs.plane, s = store.s;
    if (s.orient === "axial") return { axis: "z", value: p.o[2] };
    if (s.orient === "coronal") return { axis: "y", value: p.o[1] };
    if (s.orient === "sagittal") return { axis: "x", value: p.o[0] };
    return { axis: "d", value: p.d };
  }

  offsetRange(): [number, number] {
    const { ds } = this, s = store.s;
    const n = makePlane(s.orient, ds.center, 0, s.tiltA, s.tiltB).n;
    let lo = Infinity, hi = -Infinity;
    for (const arr of [ds.refLeft, ds.refRight]) for (let i = 0; i < arr.length; i += 3) {
      const v = (arr[i] - ds.center[0]) * n[0] + (arr[i + 1] - ds.center[1]) * n[1] + (arr[i + 2] - ds.center[2]) * n[2];
      lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    return [Math.floor(lo - 5), Math.ceil(hi + 5)];
  }

  update(): FrameState {
    const { ds, fs } = this;
    const s = store.s;
    const f = Math.min(Math.max(s.frame, 0), ds.T - 1);
    fs.f = f; fs.k = Math.floor(f); fs.time = f * ds.dt; fs.split = ds.splitOf(fs.k);

    // Observed motion (C1 Catmull-Rom in time) and its analytic velocity.
    ds.sample(ds.left, ds.N, f, fs.left, fs.leftVel);
    ds.sample(ds.right, ds.Nr, f, fs.right, fs.rightVel);

    // PCA mode explorer overrides the left lung with μ + a(t)·σ_m·w_m.
    fs.modeAmp = 0;
    if (s.modeExplorer >= 0) {
      this.modePhase += 1 / 60;
      const a = 2.2 * Math.sin(this.modePhase * 2 * Math.PI / 3.2);
      const c = new Float32Array(ds.K);
      c[s.modeExplorer] = a * ds.meta.coeff_scale[s.modeExplorer];
      ds.reconstruct(c, fs.left);
      fs.leftVel.fill(0);
      fs.modeAmp = a;
    }

    // AI forecast shown as a ghost: the future (f + h) or the forecast for "now" issued h steps ago.
    const h = s.horizon;
    fs.ghost = null; fs.ghostTruth = null;
    if (s.ghost !== "off" && s.modeExplorer < 0) {
      const issue = s.ghost === "future" ? f : f - h;
      if (issue >= ds.Tin - 1) {
        fs.ghost = this.fsBuf("ghost");
        ds.predictedSmooth(issue, h, fs.ghost);
        fs.ghostFrame = issue + h;
        if (fs.ghostFrame <= ds.T - 1) {
          fs.ghostTruth = this.fsBuf("ghostTruth");
          ds.sample(ds.left, ds.N, fs.ghostFrame, fs.ghostTruth);
        }
      }
    }

    this.updateScalars(s);
    this.updatePlaneAndSlices(s);
    this.updateTarget(s);
    this.updateMaterial();

    fs.volumeL = ds.signalAt(2, f); fs.volumeR = ds.signalAt(3, f); fs.domeSI = ds.signalAt(0, f);
    const k = Math.min(fs.k, ds.T - 2);
    fs.flowL = (ds.signal(2, k + 1) - ds.signal(2, k)) / ds.dt;
    fs.flowR = (ds.signal(3, k + 1) - ds.signal(3, k)) / ds.dt;
    return fs;
  }

  private bufs: Record<string, Float32Array> = {};
  private fsBuf(name: string): Float32Array {
    return (this.bufs[name] ??= new Float32Array(this.ds.N * 3));
  }

  private updateScalars(s: AppState): void {
    const { ds, fs } = this;
    const mode = s.colorMode;
    fs.scalarLabel = SCALAR_LABEL[mode];
    if (mode === "tissue") { fs.leftScalar = null; fs.rightScalar = null; }
    else {
      fs.leftScalar = this.fsScalar("L", ds.Ns); fs.rightScalar = this.fsScalar("R", ds.Nrs);
      const L = fs.leftScalar, R = fs.rightScalar;
      if (mode === "displacement") {
        magnitudeFrom(fs.left, ds.refLeft, L); magnitudeFrom(fs.right, ds.refRight, R);
        fs.scalarRange = [0, 18]; fs.scalarDiverging = false;
      } else if (mode === "velocity") {
        for (let i = 0; i < ds.Ns; i++) L[i] = fs.leftVel[3 * i + 2];
        for (let i = 0; i < ds.Nrs; i++) R[i] = fs.rightVel[3 * i + 2];
        fs.scalarRange = [-20, 20]; fs.scalarDiverging = true;
      } else if (mode === "strain") {
        areaStrain(fs.left, ds.leftFaces, this.faceArea0L, this.vfL, L);
        areaStrain(fs.right, ds.rightFaces, this.faceArea0R, this.vfR, R);
        fs.scalarRange = [-15, 15]; fs.scalarDiverging = true;
      } else if (mode === "error") {
        // Error of the forecast for "now" issued h steps ago (right lung: not modelled → 0).
        const issue = fs.f - s.horizon;
        if (issue >= ds.Tin - 1) {
          const p = this.fsBuf("errPred");
          ds.predictedSmooth(issue, s.horizon, p);
          magnitudeFrom(p, fs.left, L);
        } else L.fill(0);
        fs.rightScalar = null; // the right lung is not modelled: keep it as tissue
        fs.scalarRange = [0, 5]; fs.scalarDiverging = false;
      }
    }
    // Ghost colouring in compare mode: per-vertex error against the observed shape at the same time.
    fs.ghostScalar = null;
    if (fs.ghost && fs.ghostTruth && s.ghost === "compare") {
      fs.ghostScalar = this.fsScalar("G", ds.Ns);
      magnitudeFrom(fs.ghost, fs.ghostTruth, fs.ghostScalar);
    }
  }

  private scal: Record<string, Float32Array> = {};
  private fsScalar(name: string, n: number): Float32Array { return (this.scal[name] ??= new Float32Array(n)); }

  private updatePlaneAndSlices(s: AppState): void {
    const { ds, fs } = this;
    const key = `${s.orient}|${s.offset.toFixed(2)}|${s.tiltA}|${s.tiltB}`;
    if (key !== this.planeKey) {
      this.planeKey = key;
      fs.plane = makePlane(s.orient, ds.center, s.offset, s.tiltA, s.tiltB);
      fs.planeVersion = ++this.planeVersion;
      fs.contourRef = this.slicerL.slice(ds.refLeft, fs.plane);
      this.predAreaCache.clear();
      this.buildMaterial();
      this.recomputeSeries();
    }
    fs.contour = this.slicerL.slice(fs.left, fs.plane);
    fs.contourRight = this.slicerR.slice(fs.right, fs.plane);
    fs.contourPred = fs.ghost ? this.slicerL.slice(fs.ghost, fs.plane) : null;
    fs.contourTruthFuture = fs.ghostTruth ? this.slicerL.slice(fs.ghostTruth, fs.plane) : null;
    fs.dice = null;
  }

  /** Dice is a rasterised overlap — computed at a lower rate by the slice panel. */
  computeDice(): number | null {
    const { fs } = this;
    if (!fs.contourPred || !fs.contourTruthFuture) return null;
    fs.dice = diceCoefficient(fs.contourPred.loops2, fs.contourTruthFuture.loops2, 1.5);
    return fs.dice;
  }

  private recomputeSeries(): void {
    const { ds, fs } = this;
    for (let t = 0; t < ds.T; t++) {
      const c = this.slicerL.slice(ds.frameView(ds.left, ds.N, t), fs.plane);
      this.series.area[t] = c.area; this.series.cu[t] = c.cu; this.series.cv[t] = c.cv;
    }
    this.series.version = this.planeVersion;
  }

  /** Forecast slice area/centroid for frame k+h issued at k (cached per plane). */
  predictedSliceAt(k: number, h: number): [number, number, number] | null {
    const { ds, fs } = this;
    if (!ds.hasPrediction(k) || k + h > ds.T - 1 + 8) return null;
    const key = k * 8 + h;
    const hit = this.predAreaCache.get(key);
    if (hit) return hit;
    const p = this.scratchPred;
    p.set(ds.frameView(ds.left, ds.N, k));
    const dc = ds.deltaCoeffs(k, h), D = ds.N * 3;
    for (let m = 0; m < ds.K; m++) { const a = dc[m]; const row = m * D; for (let i = 0; i < D; i++) p[i] += a * ds.comps[row + i]; }
    const c = this.slicerL.slice(p, fs.plane);
    const out: [number, number, number] = [c.area, c.cu, c.cv];
    if (this.predAreaCache.size > 4000) this.predAreaCache.clear();
    this.predAreaCache.set(key, out);
    return out;
  }

  private updateTarget(s: AppState): void {
    const { ds, fs } = this;
    if (!s.targetRef) { fs.target = null; return; }
    const key = s.targetRef.map((v) => v.toFixed(3)).join(",");
    if (key !== this.targetKey) {
      this.targetKey = key;
      const st = buildStencil(s.targetRef, ds.refLeft, ds.N);
      const B = forecastBasis(st, ds.comps, ds.K, ds.N);
      const obs = new Float32Array(ds.T * 3);
      for (let t = 0; t < ds.T; t++) evalStencil(st, ds.frameView(ds.left, ds.N, t), obs, 3 * t);
      const predSeries: Float32Array[] = [];
      for (let hh = 1; hh <= ds.H; hh++) {
        const ps = new Float32Array(ds.T * 3).fill(NaN);
        for (let k = ds.Tin - 1; k + hh < ds.T; k++) {
          const dc = ds.deltaCoeffs(k, hh);
          for (let a = 0; a < 3; a++) {
            let v = obs[3 * k + a];
            for (let m = 0; m < ds.K; m++) v += dc[m] * B[3 * m + a];
            ps[3 * (k + hh) + a] = v;
          }
        }
        predSeries.push(ps);
      }
      fs.target = { ref: [...s.targetRef] as V3, pos: [0, 0, 0], disp: [0, 0, 0], pred: null, truthFuture: null, err: null,
                    obs, predSeries, B, stencil: st };
    }
    const T = fs.target!;
    evalStencil(T.stencil, fs.left, T.pos);
    for (let a = 0; a < 3; a++) T.disp[a] = T.pos[a] - T.ref[a];
    const h = s.horizon;
    T.pred = null; T.truthFuture = null; T.err = null;
    if (s.modeExplorer < 0 && fs.f >= ds.Tin - 1) {
      // forecast for f + h issued at f: Catmull-Rom over issue frames of  x(k) + Δc_{k,h}·B
      T.pred = sampleSeries(T.predSeries[h - 1], ds.T, fs.f + h);
      if (fs.f + h <= ds.T - 1) {
        T.truthFuture = sampleSeries(T.obs, ds.T, fs.f + h);
        T.err = Math.hypot(T.pred[0] - T.truthFuture[0], T.pred[1] - T.truthFuture[1], T.pred[2] - T.truthFuture[2]);
      }
    }
  }

  private buildMaterial(): void {
    const { ds, fs } = this;
    const c = fs.contourRef;
    if (!c.loops2.length) { fs.material = null; return; }
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const L of c.loops2) for (let i = 0; i < L.length; i += 2) {
      u0 = Math.min(u0, L[i]); u1 = Math.max(u1, L[i]); v0 = Math.min(v0, L[i + 1]); v1 = Math.max(v1, L[i + 1]);
    }
    const step = Math.max(4, Math.sqrt(((u1 - u0) * (v1 - v0)) / 900));
    const nu = Math.floor((u1 - u0) / step) + 1, nv = Math.floor((v1 - v0) / step) + 1;
    const id = new Int32Array(nu * nv).fill(-1);
    const ref2: number[] = [], stencils: Stencil[] = [];
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const u = u0 + i * step + 0.5 * ((u1 - u0) - (nu - 1) * step), v = v0 + j * step + 0.5 * ((v1 - v0) - (nv - 1) * step);
      if (!insideLoops(c.loops2, u, v)) continue;
      id[j * nu + i] = ref2.length / 2;
      ref2.push(u, v);
      stencils.push(buildStencil(fromPlane(fs.plane, u, v), ds.refLeft, ds.N));
    }
    const tris: number[] = [];
    for (let j = 0; j + 1 < nv; j++) for (let i = 0; i + 1 < nu; i++) {
      const a = id[j * nu + i], b = id[j * nu + i + 1], cc = id[(j + 1) * nu + i], d = id[(j + 1) * nu + i + 1];
      if (a >= 0 && b >= 0 && cc >= 0 && d >= 0) tris.push(a, b, d, a, d, cc);
    }
    const M = stencils.length;
    fs.material = M ? { ref2: Float32Array.from(ref2), cur3: new Float32Array(M * 3), cur2: new Float32Array(M * 3),
                        tris: Uint32Array.from(tris), stencils } : null;
  }

  private updateMaterial(): void {
    const { fs } = this;
    const m = fs.material;
    if (!m) return;
    for (let i = 0; i < m.stencils.length; i++) {
      evalStencil(m.stencils[i], fs.left, m.cur3, 3 * i);
      const [u, v, w] = toPlane(fs.plane, m.cur3[3 * i], m.cur3[3 * i + 1], m.cur3[3 * i + 2]);
      m.cur2[3 * i] = u; m.cur2[3 * i + 1] = v; m.cur2[3 * i + 2] = w;
    }
  }
}

// ---------------------------------------------------------------------------------------- helpers
function magnitudeFrom(a: Float32Array, b: Float32Array, out: Float32Array): void {
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]);
  }
}

function faceAreas(pos: ArrayLike<number>, faces: Uint32Array): Float64Array {
  const out = new Float64Array(faces.length / 3);
  for (let f = 0; f < out.length; f++) {
    const a = 3 * faces[3 * f], b = 3 * faces[3 * f + 1], c = 3 * faces[3 * f + 2];
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    out[f] = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }
  return out;
}

function vertexFaces(faces: Uint32Array, n: number): { ptr: Uint32Array; idx: Uint32Array } {
  const lists: number[][] = Array.from({ length: n }, () => []);
  for (let f = 0; f < faces.length / 3; f++) for (let j = 0; j < 3; j++) lists[faces[3 * f + j]].push(f);
  const ptr = new Uint32Array(n + 1), idx: number[] = [];
  lists.forEach((l, v) => { ptr[v] = idx.length; idx.push(...l); });
  ptr[n] = idx.length;
  return { ptr, idx: Uint32Array.from(idx) };
}

/** Local surface area strain ε_A = (Σ A_f / Σ A_f⁰ − 1)·100 over the faces around each vertex. */
function areaStrain(pos: Float32Array, faces: Uint32Array, a0: Float64Array, vf: { ptr: Uint32Array; idx: Uint32Array }, out: Float32Array): void {
  const a = faceAreas(pos, faces);
  for (let v = 0; v < out.length; v++) {
    let s = 0, s0 = 0;
    for (let p = vf.ptr[v]; p < vf.ptr[v + 1]; p++) { s += a[vf.idx[p]]; s0 += a0[vf.idx[p]]; }
    out[v] = s0 > 0 ? (s / s0 - 1) * 100 : 0;
  }
}

const _w = new Float64Array(4);
/** Catmull-Rom sample of a (T, 3) series at fractional frame f, skipping NaN neighbours. */
export function sampleSeries(series: Float32Array, T: number, f: number): V3 {
  const fc = Math.min(Math.max(f, 0), T - 1);
  const k = Math.min(Math.floor(fc), T - 2);
  crWeights(fc - k, _w);
  const ids = [Math.max(k - 1, 0), k, k + 1, Math.min(k + 2, T - 1)];
  const out: V3 = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    const v = ids.map((i) => series[3 * i + a]);
    if (v.some((x) => Number.isNaN(x))) {
      const t = fc - k; // fall back to linear interpolation between the two valid inner samples
      out[a] = Number.isNaN(v[1]) ? v[2] : Number.isNaN(v[2]) ? v[1] : (1 - t) * v[1] + t * v[2];
    } else out[a] = _w[0] * v[0] + _w[1] * v[1] + _w[2] * v[2] + _w[3] * v[3];
  }
  return out;
}
