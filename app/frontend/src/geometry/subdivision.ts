// Loop subdivision expressed as a fixed sparse linear operator: fine = S · coarse.
// Because the rule is linear, S is built once per topology and applied every frame.

export interface SparseOp { rows: number; ptr: Uint32Array; idx: Uint32Array; w: Float32Array }
export interface SubdivLevel { faces: Uint32Array; nVerts: number; op: SparseOp }

export function loopSubdivide(faces: Uint32Array, nVerts: number): SubdivLevel {
  const nF = faces.length / 3;
  const edgeOf = new Map<number, number>();
  const ea: number[] = [], eb: number[] = [], opp: number[][] = [];
  const faceEdge = new Uint32Array(nF * 3);
  for (let f = 0; f < nF; f++) {
    for (let j = 0; j < 3; j++) {
      const a = faces[3 * f + j], b = faces[3 * f + ((j + 1) % 3)], c = faces[3 * f + ((j + 2) % 3)];
      const lo = Math.min(a, b), hi = Math.max(a, b);
      const key = lo * nVerts + hi;
      let e = edgeOf.get(key);
      if (e === undefined) { e = ea.length; edgeOf.set(key, e); ea.push(lo); eb.push(hi); opp.push([c]); }
      else opp[e].push(c);
      faceEdge[3 * f + j] = e;
    }
  }
  const nE = ea.length;
  const nbr: number[][] = Array.from({ length: nVerts }, () => []);
  const boundaryNbr: number[][] = Array.from({ length: nVerts }, () => []);
  for (let e = 0; e < nE; e++) {
    nbr[ea[e]].push(eb[e]); nbr[eb[e]].push(ea[e]);
    if (opp[e].length === 1) { boundaryNbr[ea[e]].push(eb[e]); boundaryNbr[eb[e]].push(ea[e]); }
  }
  const rows = nVerts + nE;
  const ptr = new Uint32Array(rows + 1);
  const idx: number[] = [], w: number[] = [];
  let r = 0;
  for (let v = 0; v < nVerts; v++, r++) {
    ptr[r] = idx.length;
    if (boundaryNbr[v].length === 2) {
      idx.push(v, boundaryNbr[v][0], boundaryNbr[v][1]); w.push(0.75, 0.125, 0.125);
    } else {
      const n = nbr[v].length;
      const beta = n === 3 ? 3 / 16 : 3 / (8 * n);
      idx.push(v); w.push(1 - n * beta);
      for (const u of nbr[v]) { idx.push(u); w.push(beta); }
    }
  }
  for (let e = 0; e < nE; e++, r++) {
    ptr[r] = idx.length;
    if (opp[e].length === 2) { idx.push(ea[e], eb[e], opp[e][0], opp[e][1]); w.push(0.375, 0.375, 0.125, 0.125); }
    else { idx.push(ea[e], eb[e]); w.push(0.5, 0.5); }
  }
  ptr[rows] = idx.length;
  const out = new Uint32Array(nF * 12);
  for (let f = 0; f < nF; f++) {
    const v0 = faces[3 * f], v1 = faces[3 * f + 1], v2 = faces[3 * f + 2];
    const m01 = nVerts + faceEdge[3 * f], m12 = nVerts + faceEdge[3 * f + 1], m20 = nVerts + faceEdge[3 * f + 2];
    out.set([v0, m01, m20, v1, m12, m01, v2, m20, m12, m01, m12, m20], 12 * f);
  }
  return { faces: out, nVerts: rows, op: { rows, ptr, idx: Uint32Array.from(idx), w: Float32Array.from(w) } };
}

/** dst[r] = Σ w · src[idx]  for `comps` interleaved components per vertex. */
export function applyOp(op: SparseOp, src: ArrayLike<number>, dst: Float32Array, comps = 3): void {
  const { rows, ptr, idx, w } = op;
  if (comps === 3) {
    for (let r = 0; r < rows; r++) {
      let x = 0, y = 0, z = 0;
      for (let p = ptr[r]; p < ptr[r + 1]; p++) {
        const j = idx[p] * 3, ww = w[p];
        x += ww * src[j]; y += ww * src[j + 1]; z += ww * src[j + 2];
      }
      dst[3 * r] = x; dst[3 * r + 1] = y; dst[3 * r + 2] = z;
    }
  } else {
    for (let r = 0; r < rows; r++) {
      let s = 0;
      for (let p = ptr[r]; p < ptr[r + 1]; p++) s += w[p] * src[idx[p]];
      dst[r] = s;
    }
  }
}

/** Chain of subdivision levels with scratch buffers: coarse (n0 verts) -> finest. */
export class Subdivider {
  readonly levels: SubdivLevel[] = [];
  private readonly scratch: Float32Array[] = [];
  private readonly scratch1: Float32Array[] = [];
  readonly faces: Uint32Array;
  readonly nVerts: number;

  constructor(faces: Uint32Array, nVerts: number, nLevels: number) {
    let f = faces, n = nVerts;
    for (let l = 0; l < nLevels; l++) {
      const lv = loopSubdivide(f, n);
      this.levels.push(lv);
      f = lv.faces; n = lv.nVerts;
      this.scratch.push(new Float32Array(n * 3));
      this.scratch1.push(new Float32Array(n));
    }
    this.faces = f; this.nVerts = n;
  }

  /** Coarse positions (or any per-vertex field with `comps` components) -> finest level, into `dst`. */
  apply(src: ArrayLike<number>, dst: Float32Array, comps: 1 | 3 = 3): void {
    let cur: ArrayLike<number> = src;
    const last = this.levels.length - 1;
    this.levels.forEach((lv, l) => {
      const out = l === last ? dst : comps === 3 ? this.scratch[l] : this.scratch1[l];
      applyOp(lv.op, cur, out, comps);
      cur = out;
    });
  }
}

/** Undirected edge list of a triangle mesh (each edge once), as CSR adjacency. */
export function adjacency(faces: Uint32Array, nVerts: number): { ptr: Uint32Array; idx: Uint32Array } {
  const sets: Set<number>[] = Array.from({ length: nVerts }, () => new Set());
  for (let f = 0; f < faces.length; f += 3) {
    for (let j = 0; j < 3; j++) {
      const a = faces[f + j], b = faces[f + ((j + 1) % 3)];
      sets[a].add(b); sets[b].add(a);
    }
  }
  const ptr = new Uint32Array(nVerts + 1);
  const idx: number[] = [];
  sets.forEach((s, v) => { ptr[v] = idx.length; idx.push(...s); });
  ptr[nVerts] = idx.length;
  return { ptr, idx: Uint32Array.from(idx) };
}
