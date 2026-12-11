// Plane ∩ triangle-mesh cross-sections (marching edges), polygon area/centroid and rasterised Dice.

export type V3 = [number, number, number];

export interface Plane {
  n: V3;   // unit normal
  d: number; // plane:  n·x = d
  o: V3;   // origin on the plane (u = v = 0)
  e1: V3;  // in-plane orthonormal basis
  e2: V3;
}

export interface Contour {
  loops2: Float32Array[]; // (u, v) pairs per closed loop
  loops3: Float32Array[]; // (x, y, z) per loop
  area: number;           // mm^2 (sum over loops)
  cu: number; cv: number; // area-weighted centroid in plane coordinates
  perimeter: number;
  extremes: { uMin: [number, number]; uMax: [number, number]; vMin: [number, number]; vMax: [number, number] } | null;
  nCrossings: number;
  /** One crossing edge, kept to show the interpolation formula with real numbers. */
  sample: { a: number; b: number; sa: number; sb: number; t: number; xa: V3; xb: V3; p: V3 } | null;
}

export const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** Plane through `center` + offset·n; `n` from the orientation preset rotated by tilts (deg). */
export function makePlane(orient: string, center: V3, offset: number, tiltA: number, tiltB: number): Plane {
  // Data axes: x lateral (left lung at +x), y antero-posterior, z cranio-caudal (+ = superior).
  // Every preset is right-handed (e1 × e2 = n) with v = e2 pointing "up" in the 2D view.
  let n: V3, e1: V3, e2: V3;
  switch (orient) {
    case "axial": n = [0, 0, 1]; e1 = [1, 0, 0]; e2 = [0, 1, 0]; break;
    case "sagittal": n = [1, 0, 0]; e1 = [0, 1, 0]; e2 = [0, 0, 1]; break;
    default: n = [0, -1, 0]; e1 = [1, 0, 0]; e2 = [0, 0, 1]; // coronal (oblique starts coronal)
  }
  if (orient === "oblique" && (tiltA || tiltB)) {
    const rot = (v: V3, axis: V3, deg: number): V3 => {
      const t = (deg * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t);
      const k = axis, kv = cross(k, v), kd = dot(k, v);
      return [0, 1, 2].map((i) => v[i] * c + kv[i] * s + k[i] * kd * (1 - c)) as V3;
    };
    const a0 = e1, b0 = e2;
    n = norm(rot(rot(n, a0, tiltA), b0, tiltB));
    e1 = rot(rot(e1, a0, tiltA), b0, tiltB);
    e2 = norm(cross(n, e1));
    e1 = norm(cross(e2, n));
  }
  const o: V3 = [center[0] + offset * n[0], center[1] + offset * n[1], center[2] + offset * n[2]];
  return { n, d: dot(n, o), o, e1, e2 };
}

export function toPlane(p: Plane, x: number, y: number, z: number): [number, number, number] {
  const dx = x - p.o[0], dy = y - p.o[1], dz = z - p.o[2];
  return [dx * p.e1[0] + dy * p.e1[1] + dz * p.e1[2], dx * p.e2[0] + dy * p.e2[1] + dz * p.e2[2],
          dx * p.n[0] + dy * p.n[1] + dz * p.n[2]];
}

export function fromPlane(p: Plane, u: number, v: number, w = 0): V3 {
  return [0, 1, 2].map((i) => p.o[i] + u * p.e1[i] + v * p.e2[i] + w * p.n[i]) as V3;
}

export class MeshSlicer {
  private readonly ea: Uint32Array; private readonly eb: Uint32Array;
  private readonly faceEdges: Uint32Array;
  private readonly s: Float64Array;
  private readonly hit: Int32Array;
  private readonly link: Int32Array; // two neighbours per crossing edge
  readonly nEdges: number;

  constructor(faces: Uint32Array, private readonly nVerts: number) {
    const map = new Map<number, number>();
    const a: number[] = [], b: number[] = [];
    this.faceEdges = new Uint32Array(faces.length);
    for (let f = 0; f < faces.length; f += 3) {
      for (let j = 0; j < 3; j++) {
        const p = faces[f + j], q = faces[f + ((j + 1) % 3)];
        const lo = Math.min(p, q), hi = Math.max(p, q), key = lo * nVerts + hi;
        let e = map.get(key);
        if (e === undefined) { e = a.length; map.set(key, e); a.push(lo); b.push(hi); }
        this.faceEdges[f + j] = e;
      }
    }
    this.ea = Uint32Array.from(a); this.eb = Uint32Array.from(b); this.nEdges = a.length;
    this.s = new Float64Array(nVerts);
    this.hit = new Int32Array(this.nEdges);
    this.link = new Int32Array(this.nEdges * 2);
  }

  /** Signed distance of every vertex is computed once; points exactly on the plane count as +. */
  slice(pos: ArrayLike<number>, pl: Plane): Contour {
    const { s, ea, eb, hit, link, faceEdges } = this;
    for (let i = 0; i < this.nVerts; i++) {
      s[i] = pl.n[0] * pos[3 * i] + pl.n[1] * pos[3 * i + 1] + pl.n[2] * pos[3 * i + 2] - pl.d;
    }
    hit.fill(-1);
    link.fill(-1);
    const px: number[] = [];
    let nHit = 0;
    let sample: Contour["sample"] = null;
    for (let e = 0; e < this.nEdges; e++) {
      const sa = s[ea[e]], sb = s[eb[e]];
      if ((sa >= 0) !== (sb >= 0)) {
        const t = sa / (sa - sb);
        const ia = 3 * ea[e], ib = 3 * eb[e];
        const p: V3 = [pos[ia] + t * (pos[ib] - pos[ia]), pos[ia + 1] + t * (pos[ib + 1] - pos[ia + 1]),
                       pos[ia + 2] + t * (pos[ib + 2] - pos[ia + 2])];
        px.push(p[0], p[1], p[2]);
        if (!sample) sample = { a: ea[e], b: eb[e], sa, sb, t, xa: [pos[ia], pos[ia + 1], pos[ia + 2]], xb: [pos[ib], pos[ib + 1], pos[ib + 2]], p };
        hit[e] = nHit++;
      }
    }
    const empty: Contour = { loops2: [], loops3: [], area: 0, cu: 0, cv: 0, perimeter: 0, extremes: null, nCrossings: 0, sample: null };
    if (!nHit) return empty;
    const addLink = (e: number, other: number): void => {
      if (link[2 * e] < 0) link[2 * e] = other; else link[2 * e + 1] = other;
    };
    for (let f = 0; f < faceEdges.length; f += 3) {
      const c: number[] = [];
      for (let j = 0; j < 3; j++) if (hit[faceEdges[f + j]] >= 0) c.push(faceEdges[f + j]);
      if (c.length === 2) { addLink(c[0], c[1]); addLink(c[1], c[0]); }
    }
    const visited = new Uint8Array(this.nEdges);
    const loops2: Float32Array[] = [], loops3: Float32Array[] = [];
    let areaSum = 0, cuSum = 0, cvSum = 0, perim = 0;
    let uMin: [number, number] = [Infinity, 0], uMax: [number, number] = [-Infinity, 0];
    let vMin: [number, number] = [0, Infinity], vMax: [number, number] = [0, -Infinity];
    for (let e0 = 0; e0 < this.nEdges; e0++) {
      if (hit[e0] < 0 || visited[e0]) continue;
      const pts3: number[] = [], pts2: number[] = [];
      let prev = -1, cur = e0;
      while (cur >= 0 && !visited[cur]) {
        visited[cur] = 1;
        const h = 3 * hit[cur];
        const x = px[h], y = px[h + 1], z = px[h + 2];
        pts3.push(x, y, z);
        const [u, v] = toPlane(pl, x, y, z);
        pts2.push(u, v);
        if (u < uMin[0]) uMin = [u, v];
        if (u > uMax[0]) uMax = [u, v];
        if (v < vMin[1]) vMin = [u, v];
        if (v > vMax[1]) vMax = [u, v];
        const a = link[2 * cur], b = link[2 * cur + 1];
        const next = a !== prev ? a : b;
        prev = cur; cur = next;
      }
      if (pts2.length < 6) continue;
      // Shoelace area and polygon centroid.
      let A = 0, cx = 0, cy = 0;
      const m = pts2.length / 2;
      for (let i = 0; i < m; i++) {
        const j = (i + 1) % m;
        const ui = pts2[2 * i], vi = pts2[2 * i + 1], uj = pts2[2 * j], vj = pts2[2 * j + 1];
        const cr = ui * vj - uj * vi;
        A += cr; cx += (ui + uj) * cr; cy += (vi + vj) * cr;
        perim += Math.hypot(uj - ui, vj - vi);
      }
      A *= 0.5;
      if (Math.abs(A) > 1e-9) {
        cx /= 6 * A; cy /= 6 * A;
        areaSum += Math.abs(A); cuSum += Math.abs(A) * cx; cvSum += Math.abs(A) * cy;
      }
      loops2.push(Float32Array.from(pts2));
      loops3.push(Float32Array.from(pts3));
    }
    if (!loops2.length) return empty;
    return {
      loops2, loops3, area: areaSum,
      cu: areaSum ? cuSum / areaSum : 0, cv: areaSum ? cvSum / areaSum : 0, perimeter: perim,
      extremes: { uMin, uMax, vMin, vMax }, nCrossings: nHit, sample,
    };
  }
}

/** Even-odd point-in-polygon over all loops. */
export function insideLoops(loops: Float32Array[], u: number, v: number): boolean {
  let inside = false;
  for (const L of loops) {
    const m = L.length / 2;
    for (let i = 0, j = m - 1; i < m; j = i++) {
      const ui = L[2 * i], vi = L[2 * i + 1], uj = L[2 * j], vj = L[2 * j + 1];
      if (vi > v !== vj > v && u < ((uj - ui) * (v - vi)) / (vj - vi) + ui) inside = !inside;
    }
  }
  return inside;
}

/** Dice similarity of two cross-sections, rasterised on a shared grid (resolution in mm). */
export function diceCoefficient(a: Float32Array[], b: Float32Array[], res = 1.5): number | null {
  if (!a.length || !b.length) return null;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const L of [...a, ...b]) for (let i = 0; i < L.length; i += 2) {
    u0 = Math.min(u0, L[i]); u1 = Math.max(u1, L[i]); v0 = Math.min(v0, L[i + 1]); v1 = Math.max(v1, L[i + 1]);
  }
  let na = 0, nb = 0, nab = 0;
  for (let v = v0 + res / 2; v < v1; v += res) {
    for (let u = u0 + res / 2; u < u1; u += res) {
      const ia = insideLoops(a, u, v), ib = insideLoops(b, u, v);
      if (ia) na++;
      if (ib) nb++;
      if (ia && ib) nab++;
    }
  }
  return na + nb ? (2 * nab) / (na + nb) : null;
}
