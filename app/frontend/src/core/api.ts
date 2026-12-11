// Typed access to the viewer backend.

export interface EncodedArray { dtype: "f32"; shape: number[]; data: string }
export interface Arr { data: Float32Array; shape: number[] }

export interface Meta {
  contract: Record<string, unknown> & { limitations: string[]; architecture: string; model_version: string };
  config: { model: { architecture: string; hidden_dim: number; num_layers: number; dropout: number };
            windows: { input_steps: number; prediction_steps: number }; pca: { n_components: number } };
  metrics: { models: Record<string, { rmse: number[]; vertex_displacement_error_mean: number[]; n_windows: number }>;
             pca_reconstruction_rmse: number; explained_variance_ratio_cumulative: number;
             inference_latency_ms_per_window: number };
  metadata: { sequence_id: string; subject_id: string; fold: number; model_version: string; generalisation_scope: string };
  assets: { split: Record<"train" | "val" | "test", [number, number][]>; contralateral_sequence_id: string;
            left: { n_surface_points: number }; right: { n_vertices: number; n_surface_points: number } };
  n_frames: number; time_step_s: number; input_steps: number; prediction_steps: number;
  n_components: number; n_vertices: number; n_surface_points: number;
  coeff_mean: number[]; coeff_scale: number[]; explained_ratio: number[]; n_parameters: number;
  onnx_providers: string[]; replay_max_abs_mm: number;
  test_summary: { n_windows: number; pca_lstm: number[]; persistence: number[]; constant_velocity: number[] };
  blobs: Record<string, { dtype: "f32" | "i32"; shape: number[]; bytes: number }>;
}

export interface LayerTrace { i: Arr; f: Arr; g: Arr; o: Arr; c: Arr; h: Arr }
export interface Trace {
  frame: number | null; time_s?: number; window?: [number, number]; split: string; window_splits?: string[];
  coeffs: Arr; z: Arr; layers: LayerTrace[]; head_pre: Arr; head_act: Arr;
  deltas_z: Arr; deltas_z_numpy: Arr; deltas_c: Arr; parity_max_abs: number;
  displacement: { mean_mm: number[]; p95_mm: number[]; max_mm: number[]; magnitude_last: Arr };
  timing: { official_ms: number; numpy_ms: number };
  truth?: { available: boolean[]; rmse: Record<string, (number | null)[]>; vde_mm: (number | null)[] };
}

export function decode(e: EncodedArray): Arr {
  const bin = atob(e.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return { data: new Float32Array(bytes.buffer), shape: e.shape };
}

function decodeTrace(raw: Record<string, unknown>): Trace {
  const walk = (v: unknown): unknown => {
    if (v && typeof v === "object") {
      const o = v as Record<string, unknown>;
      if (o.dtype === "f32" && typeof o.data === "string" && Array.isArray(o.shape)) return decode(o as unknown as EncodedArray);
      if (Array.isArray(v)) return v.map(walk);
      const out: Record<string, unknown> = {};
      for (const [k, val] of Object.entries(o)) out[k] = walk(val);
      return out;
    }
    return v;
  };
  return walk(raw) as Trace;
}

export async function fetchMeta(): Promise<Meta> {
  const r = await fetch("/api/meta");
  if (!r.ok) throw new Error(`/api/meta → ${r.status}`);
  return r.json();
}

/** Streams a binary blob, reporting decompressed bytes so progress is exact with gzip. */
export async function fetchBlob(name: string, onBytes: (n: number) => void): Promise<ArrayBuffer> {
  const r = await fetch(`/api/blob/${name}`);
  if (!r.ok || !r.body) throw new Error(`/api/blob/${name} → ${r.status}`);
  const total = Number(r.headers.get("X-Raw-Length") ?? 0);
  const out = new Uint8Array(total || 1);
  const reader = r.body.getReader();
  let offset = 0;
  const chunks: Uint8Array[] = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (total && offset + value.length <= total) out.set(value, offset);
    else chunks.push(value);
    offset += value.length;
    onBytes(value.length);
  }
  if (!total || chunks.length) {
    const merged = new Uint8Array(offset);
    let o = 0;
    if (total) { merged.set(out.subarray(0, Math.min(total, offset)), 0); o = Math.min(total, offset); }
    for (const c of chunks) { merged.set(c, o); o += c.length; }
    return merged.buffer;
  }
  return out.buffer;
}

export async function fetchTrace(frame: number, signal?: AbortSignal): Promise<Trace> {
  const r = await fetch(`/api/trace/${frame}`, { signal });
  if (!r.ok) throw new Error(`/api/trace/${frame} → ${r.status}`);
  return decodeTrace(await r.json());
}

export async function predictFrames(frames: Float32Array, shape: [number, number, number]): Promise<Trace> {
  const bytes = new Uint8Array(frames.buffer, frames.byteOffset, frames.byteLength);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  const r = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frames: { dtype: "f32", shape, data: btoa(bin) } }),
  });
  if (!r.ok) throw new Error(`/api/predict → ${r.status}: ${await r.text()}`);
  return decodeTrace(await r.json());
}
