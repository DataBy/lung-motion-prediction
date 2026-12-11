// Interactive soft-tissue layer: a damped spring network riding on top of the measured motion.
//
// Each surface vertex carries an offset δ_i from its measured position x_i(t). The offsets obey
//   δ̈_i = −k δ_i − c δ̇_i + κ · (1/|N_i|) Σ_{j∈N_i} (δ_j − δ_i) + g_i
// (tethering to the measured anatomy, viscous damping, membrane coupling, user grab force),
// integrated with semi-implicit (symplectic) Euler at a fixed sub-step. The measured data are never
// modified: the layer only adds a transient, visual elastic response when the tissue is touched.

export class SoftTissue {
  readonly offs: Float32Array;
  readonly vel: Float32Array;
  private readonly acc: Float32Array;
  private readonly grabW: Float32Array;
  private grabbing = false;
  private readonly grabDelta = new Float32Array(3);
  private readonly invDeg: Float32Array;
  readonly maxOffset = 45;
  readonly subStep = 1 / 240;

  constructor(readonly n: number, private readonly adj: { ptr: Uint32Array; idx: Uint32Array },
              private readonly ref: Float32Array) {
    this.offs = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.acc = new Float32Array(n * 3);
    this.grabW = new Float32Array(n);
    this.invDeg = new Float32Array(n);
    for (let i = 0; i < n; i++) this.invDeg[i] = 1 / Math.max(1, adj.ptr[i + 1] - adj.ptr[i]);
  }

  /** Gaussian influence over reference-space distance from vertex `v` (σ in mm). */
  private falloff(v: number, sigma: number, out: Float32Array): void {
    const r = this.ref, s2 = 2 * sigma * sigma;
    for (let i = 0; i < this.n; i++) {
      const dx = r[3 * i] - r[3 * v], dy = r[3 * i + 1] - r[3 * v + 1], dz = r[3 * i + 2] - r[3 * v + 2];
      out[i] = Math.exp(-(dx * dx + dy * dy + dz * dz) / s2);
    }
  }

  /** Velocity kick along `dir` (mm/s) — a poke. */
  impulse(v: number, dir: [number, number, number], speed: number, sigma = 22): void {
    const w = new Float32Array(this.n);
    this.falloff(v, sigma, w);
    for (let i = 0; i < this.n; i++) for (let a = 0; a < 3; a++) this.vel[3 * i + a] += speed * w[i] * dir[a];
  }

  beginGrab(v: number, sigma = 26): void { this.falloff(v, sigma, this.grabW); this.grabbing = true; this.grabDelta.fill(0); }
  dragTo(delta: [number, number, number]): void { this.grabDelta.set(delta); }
  endGrab(): void { this.grabbing = false; }
  get isGrabbing(): boolean { return this.grabbing; }

  reset(): void { this.offs.fill(0); this.vel.fill(0); }

  step(dt: number, k: number, c: number, kappa: number): void {
    const steps = Math.min(16, Math.max(1, Math.ceil(dt / this.subStep)));
    const h = Math.min(dt, 1 / 15) / steps;
    const { offs, vel, acc, adj, invDeg, grabW, grabDelta } = this;
    const G = 900; // grab spring (1/s²)
    for (let s = 0; s < steps; s++) {
      for (let i = 0; i < this.n; i++) {
        let lx = 0, ly = 0, lz = 0;
        for (let p = adj.ptr[i]; p < adj.ptr[i + 1]; p++) {
          const j = 3 * adj.idx[p];
          lx += offs[j] - offs[3 * i]; ly += offs[j + 1] - offs[3 * i + 1]; lz += offs[j + 2] - offs[3 * i + 2];
        }
        const L = kappa * invDeg[i];
        acc[3 * i] = -k * offs[3 * i] - c * vel[3 * i] + L * lx;
        acc[3 * i + 1] = -k * offs[3 * i + 1] - c * vel[3 * i + 1] + L * ly;
        acc[3 * i + 2] = -k * offs[3 * i + 2] - c * vel[3 * i + 2] + L * lz;
        if (this.grabbing && grabW[i] > 1e-3) {
          const g = G * grabW[i];
          acc[3 * i] += g * (grabDelta[0] * grabW[i] - offs[3 * i]);
          acc[3 * i + 1] += g * (grabDelta[1] * grabW[i] - offs[3 * i + 1]);
          acc[3 * i + 2] += g * (grabDelta[2] * grabW[i] - offs[3 * i + 2]);
        }
      }
      for (let q = 0; q < offs.length; q++) {
        vel[q] += h * acc[q];
        offs[q] += h * vel[q];
      }
    }
    // Keep the layer bounded (it is a perturbation of the measured surface, not free flight).
    for (let i = 0; i < this.n; i++) {
      const m = Math.hypot(offs[3 * i], offs[3 * i + 1], offs[3 * i + 2]);
      if (m > this.maxOffset) {
        const f = this.maxOffset / m;
        offs[3 * i] *= f; offs[3 * i + 1] *= f; offs[3 * i + 2] *= f;
      }
    }
  }

  /** Kinetic + tether potential energy per unit mass (mm²/s²), for the physics readout. */
  energy(k: number): number {
    let e = 0;
    for (let q = 0; q < this.offs.length; q++) e += 0.5 * this.vel[q] ** 2 + 0.5 * k * this.offs[q] ** 2;
    return e / this.n;
  }

  maxOffsetNow(): number {
    let m = 0;
    for (let i = 0; i < this.n; i++) m = Math.max(m, Math.hypot(this.offs[3 * i], this.offs[3 * i + 1], this.offs[3 * i + 2]));
    return m;
  }
}
