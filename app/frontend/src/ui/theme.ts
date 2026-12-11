// Semantic colours (validated dark categorical slots + neutral inks) and colour ramps.
// Identity is fixed app-wide: observed data = neutral ink, AI forecast = blue, baselines = orange/aqua,
// target point = amber. Magnitudes use one-hue blue; signed quantities use blue ↔ grey ↔ red.

const hex = (r: number, g: number, b: number): string =>
  "#" + [r, g, b].map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, "0")).join("");
const parse = (h: string): [number, number, number] =>
  [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];

function rampFn(stops: [number, string][]): (t: number) => string {
  const cs = stops.map(([t, h]) => [t, parse(h)] as const);
  return (t: number) => {
    const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
    let j = 0;
    while (j < cs.length - 2 && x > cs[j + 1][0]) j++;
    const [t0, a] = cs[j], [t1, b] = cs[j + 1];
    const u = (x - t0) / (t1 - t0 || 1);
    return hex(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u);
  };
}

const seq = rampFn([[0, "#0e3d7e"], [0.35, "#1b64be"], [0.65, "#519ced"], [1, "#cce3fd"]]);
const div = rampFn([[0, "#1757ac"], [0.25, "#338ced"], [0.5, "#4a4a4a"], [0.75, "#eb6263"], [1, "#b8282b"]]);

export const COLORS = {
  observed: "#e8ebef",
  contralateral: "#8d96a3",
  ai: "#338ced",
  persistence: "#e76624",
  constVel: "#00a888",
  target: "#d28e05",
  reference: "#9c9c9c",
  surface: "#12151a",
  grid: "#232830",
  axis: "#474d57",
  text: "#e8ebef",
  text2: "#9aa3ae",
  /** Sequential magnitude ramp, t ∈ [0, 1]. */
  ramp: seq,
  /** Diverging ramp, t ∈ [−1, 1] (negative = blue). */
  diverge: (t: number) => div(0.5 + 0.5 * Math.max(-1, Math.min(1, t))),
  alpha(h: string, a: number): string {
    const [r, g, b] = parse(h);
    return `rgba(${r},${g},${b},${a})`;
  },
};

export const SPLIT_LABEL: Record<string, string> = {
  test: "PRUEBA · no visto en entrenamiento",
  train: "ENTRENAMIENTO · visto por el modelo",
  val: "VALIDACIÓN · usado para early stopping",
  purge: "ZONA DE PURGA · separa particiones",
  custom: "VENTANA PERSONALIZADA",
};
