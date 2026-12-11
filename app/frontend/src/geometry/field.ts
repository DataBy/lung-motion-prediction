// Moving-least-squares (affine) interpolation of the measured motion at arbitrary material points.
//
// For a material point X (reference configuration) with K nearest control points X_i:
//   minimise Σ w_i ‖A·[X_i − X; 1] − x_i(t)‖²  (A: 3×4 affine map, w_i Gaussian in |X_i − X|)
//   x(X, t) = A·[0; 1] = Σ α_i x_i(t),   α_i = w_i [X_i − X; 1]ᵀ M⁻¹ e₄,   M = Σ w_i p_i p_iᵀ
// The α_i are fixed per point (computed once), reproduce affine motion exactly and sum to 1.

export interface Stencil { idx: Uint32Array; alpha: Float32Array; x0: [number, number, number] }

function solve4(M: Float64Array, b: Float64Array): Float64Array {
  // Gauss-Jordan with partial pivoting on a 4×4 system (M is modified).
  const a = M, x = Float64Array.from(b);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[r * 4 + c]) > Math.abs(a[p * 4 + c])) p = r;
    if (p !== c) {
      for (let k = 0; k < 4; k++) { const t = a[c * 4 + k]; a[c * 4 + k] = a[p * 4 + k]; a[p * 4 + k] = t; }
      const t = x[c]; x[c] = x[p]; x[p] = t;
    }
    const piv = a[c * 4 + c] || 1e-12;
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = a[r * 4 + c] / piv;
      if (!f) continue;
      for (let k = c; k < 4; k++) a[r * 4 + k] -= f * a[c * 4 + k];
      x[r] -= f * x[c];
    }
  }
  for (let c = 0; c < 4; c++) x[c] /= a[c * 4 + c] || 1e-12;
  return x;
}

export function buildStencil(X: ArrayLike<number>, ref: ArrayLike<number>, nCtrl: number, K = 14): Stencil {
  const best = new Float64Array(K).fill(Infinity);
  const bi = new Int32Array(K).fill(-1);
  for (let i = 0; i < nCtrl; i++) {
    const dx = ref[3 * i] - X[0], dy = ref[3 * i + 1] - X[1], dz = ref[3 * i + 2] - X[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= best[K - 1]) continue;
    let j = K - 1;
    while (j > 0 && best[j - 1] > d2) { best[j] = best[j - 1]; bi[j] = bi[j - 1]; j--; }
    best[j] = d2; bi[j] = i;
  }
  const h2 = Math.max(best[K - 1], 1) * 0.6;
  const M = new Float64Array(16);
  const w = new Float64Array(K);
  const q = new Float64Array(K * 4);
  for (let k = 0; k < K; k++) {
    const i = bi[k];
    w[k] = Math.exp(-best[k] / h2);
    q[4 * k] = ref[3 * i] - X[0]; q[4 * k + 1] = ref[3 * i + 1] - X[1]; q[4 * k + 2] = ref[3 * i + 2] - X[2]; q[4 * k + 3] = 1;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) M[r * 4 + c] += w[k] * q[4 * k + r] * q[4 * k + c];
  }
  const tr = M[0] + M[5] + M[10] + M[15];
  for (let d = 0; d < 3; d++) M[d * 5] += 1e-6 * tr; // Tikhonov guard against near-planar stencils
  const a = solve4(M, Float64Array.of(0, 0, 0, 1));
  const alpha = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    alpha[k] = w[k] * (q[4 * k] * a[0] + q[4 * k + 1] * a[1] + q[4 * k + 2] * a[2] + a[3]);
  }
  return { idx: Uint32Array.from(bi), alpha, x0: [X[0], X[1], X[2]] };
}

/** x(t) = Σ α_i x_i(t) for one frame of control positions. */
export function evalStencil(st: Stencil, pos: ArrayLike<number>, out: Float32Array | number[], o = 0): void {
  let x = 0, y = 0, z = 0;
  for (let k = 0; k < st.idx.length; k++) {
    const j = 3 * st.idx[k], a = st.alpha[k];
    x += a * pos[j]; y += a * pos[j + 1]; z += a * pos[j + 2];
  }
  out[o] = x; out[o + 1] = y; out[o + 2] = z;
}

/** B (K_pca × 3) with  x̂(k+h) = x(k) + Δc_{k,h} · B  — the forecast of this material point. */
export function forecastBasis(st: Stencil, comps: Float32Array, nComp: number, nVerts: number): Float32Array {
  const B = new Float32Array(nComp * 3);
  const D = nVerts * 3;
  for (let m = 0; m < nComp; m++) {
    for (let k = 0; k < st.idx.length; k++) {
      const j = m * D + 3 * st.idx[k], a = st.alpha[k];
      B[3 * m] += a * comps[j]; B[3 * m + 1] += a * comps[j + 1]; B[3 * m + 2] += a * comps[j + 2];
    }
  }
  return B;
}

/**
 * Inverse map: find the material point X whose current position x(X, t) equals `target`
 * (fixed-point iteration X ← X − (x(X) − target); converges because the motion is smooth).
 */
export function pullBack(target: ArrayLike<number>, ref: ArrayLike<number>, pos: ArrayLike<number>,
                         nCtrl: number, iters = 6): [number, number, number] {
  const X: [number, number, number] = [target[0], target[1], target[2]];
  const cur = [0, 0, 0];
  for (let it = 0; it < iters; it++) {
    evalStencil(buildStencil(X, ref, nCtrl), pos, cur);
    for (let a = 0; a < 3; a++) X[a] -= cur[a] - target[a];
  }
  return X;
}
