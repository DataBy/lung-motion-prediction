// Minimal typed observable store: `set` merges a patch and notifies subscribers of changed keys.

export type Orientation = "axial" | "coronal" | "sagittal" | "oblique";
export type SliceMode = "fixed" | "material";
export type ColorMode = "tissue" | "displacement" | "velocity" | "strain" | "error";
export type GhostMode = "future" | "compare" | "off";

export interface AppState {
  playing: boolean;
  speed: number;            // playback multiplier of real time (1 = 2.25 frames/s)
  frame: number;            // fractional frame index (time = frame * dt)
  horizon: number;          // 1..4 prediction steps shown
  ghost: GhostMode;
  colorMode: ColorMode;
  showRight: boolean;
  showInterior: boolean;
  cutLung: boolean;
  showPlane: boolean;
  orient: Orientation;
  offset: number;           // plane offset along its normal, mm (relative to the lung centre)
  tiltA: number;            // oblique tilt angles, degrees
  tiltB: number;
  sliceMode: SliceMode;
  targetRef: [number, number, number] | null;  // material point (reference configuration, mm)
  mathOpen: boolean;
  mathTab: number;
  physics: boolean;         // interactive soft-tissue layer
  stiffness: number;        // k  (1/s^2)
  damping: number;          // c  (1/s)
  coupling: number;         // kappa (1/s^2)
  modeExplorer: number;     // -1 = off, else PCA mode index animated in 3D
}

type Listener = (s: AppState, changed: Set<keyof AppState>) => void;

export class Store {
  private listeners: Listener[] = [];
  constructor(public s: AppState) {}

  set(patch: Partial<AppState>): void {
    const changed = new Set<keyof AppState>();
    for (const k of Object.keys(patch) as (keyof AppState)[]) {
      if (this.s[k] !== patch[k]) changed.add(k);
    }
    if (!changed.size) return;
    Object.assign(this.s, patch);
    for (const l of this.listeners) l(this.s, changed);
  }

  on(keys: (keyof AppState)[] | "*", fn: Listener): void {
    this.listeners.push((s, changed) => {
      if (keys === "*" || keys.some((k) => changed.has(k))) fn(s, changed);
    });
  }
}

export const store = new Store({
  playing: true,
  speed: 1,
  frame: 40,
  horizon: 4,
  ghost: "future",
  colorMode: "tissue",
  showRight: true,
  showInterior: false,
  cutLung: false,
  showPlane: true,
  orient: "coronal",
  offset: 0,
  tiltA: 0,
  tiltB: 0,
  sliceMode: "fixed",
  targetRef: null,
  mathOpen: false,
  mathTab: 0,
  physics: true,
  stiffness: 60,
  damping: 6,
  coupling: 140,
  modeExplorer: -1,
});
