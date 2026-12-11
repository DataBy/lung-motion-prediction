// Overlays on the 3D view: physiology readout, toolbar (layers, forecast, colour, camera, physics),
// legend and colour bar.
import gsap from "gsap";
import type { Engine, FrameState } from "../core/engine";
import { store, type ColorMode, type GhostMode } from "../core/store";
import type { Viewport } from "../scene/viewport";
import { COLORS, SPLIT_LABEL } from "./theme";
import { icon } from "./icons";

const COLOR_MODES: [ColorMode, string][] = [
  ["tissue", "Tejido realista"], ["displacement", "|u| desplazamiento"], ["velocity", "v_z velocidad"],
  ["strain", "ε_A deformación de área"], ["error", "Error de la IA"],
];
const GHOST_MODES: [GhostMode, string, string][] = [
  ["future", "Futuro", "Holograma azul = dónde estará el pulmón en t + h según la IA"],
  ["compare", "Comparar", "Predicción para ahora emitida hace h pasos; la superficie se colorea por el error de la IA"],
  ["off", "Ocultar", "Sin holograma de predicción"],
];

export class Hud {
  private readonly info: HTMLElement;
  private readonly colorbar: HTMLElement;
  private readonly modeBanner: HTMLElement;
  private lastSplit = "";
  private autoError = false;

  constructor(host: HTMLElement, private readonly engine: Engine, private readonly vp: Viewport) {
    host.insertAdjacentHTML("beforeend", `
      <div class="hud-info" aria-live="off"></div>
      <div class="mode-banner" hidden><span class="mb-text"></span><button class="btn small" data-stop>Volver a los datos</button></div>
      <div class="toolbar">
        <div class="tb-group"><span class="tb-label">Predicción IA</span>
          <div class="seg small" role="radiogroup" aria-label="Holograma de predicción">${GHOST_MODES.map(([k, l, t]) => `<button role="radio" data-ghost="${k}" title="${t}">${l}</button>`).join("")}</div></div>
        <div class="tb-group"><span class="tb-label">Color</span>
          <select data-act="color" aria-label="Modo de color">${COLOR_MODES.map(([k, l]) => `<option value="${k}">${l}</option>`).join("")}</select></div>
        <div class="tb-group"><span class="tb-label">Capas</span>
          <div class="toggles">
            <button class="tgl" data-tgl="showPlane" title="Plano de corte">${icon("plane", 16)}<span>Plano</span></button>
            <button class="tgl" data-tgl="cutLung" title="Recortar el pulmón por el plano">${icon("scissors", 16)}<span>Cortar</span></button>
            <button class="tgl" data-tgl="showRight" title="Pulmón derecho (solo datos; el modelo es del izquierdo)">${icon("layers", 16)}<span>Pulmón der.</span></button>
            <button class="tgl" data-tgl="showInterior" title="Puntos internos de la malla (también se predicen)">${icon("target", 16)}<span>Internos</span></button>
          </div></div>
        <div class="tb-group"><span class="tb-label">Física</span>
          <div class="toggles">
            <button class="tgl" data-tgl="physics" title="Capa de tejido blando interactiva">${icon("wave", 16)}<span>Tejido</span></button>
            <button class="tgl" data-act="touch" title="Modo tocar: arrastrar deforma el tejido (o usa Shift + arrastrar)">${icon("hand", 16)}<span>Tocar</span></button>
          </div></div>
        <div class="tb-group"><span class="tb-label">Cámara</span>
          <div class="toggles">
            <button class="tgl" data-cam="front" title="Vista frontal">${icon("front", 16)}</button>
            <button class="tgl" data-cam="side" title="Vista lateral">${icon("side", 16)}</button>
            <button class="tgl" data-cam="top" title="Vista superior">${icon("top", 16)}</button>
            <button class="tgl" data-cam="plane" title="Mirar de frente al plano de corte">${icon("plane", 16)}</button>
          </div></div>
      </div>
      <div class="legend3d">
        <span><i class="sw" style="background:linear-gradient(135deg,#d98a87,#a04a55)"></i>Tejido (4D-RM real)</span>
        <span><i class="sw" style="background:${COLORS.ai}"></i>Predicción IA (holograma)</span>
        <span><i class="ln" style="border-color:${COLORS.observed}"></i>Contorno del corte</span>
        <span><i class="dot" style="background:${COLORS.target}"></i>Objetivo · <i class="ring" style="border-color:${COLORS.ai}"></i>su predicción</span>
      </div>
      <div class="colorbar" hidden></div>`);
    this.info = host.querySelector(".hud-info")!;
    this.colorbar = host.querySelector(".colorbar")!;
    this.modeBanner = host.querySelector(".mode-banner")!;
    this.modeBanner.querySelector("[data-stop]")!.addEventListener("click", () => store.set({ modeExplorer: -1 }));

    host.querySelectorAll<HTMLButtonElement>("[data-ghost]").forEach((b) => b.addEventListener("click", () => {
      // "Comparar" is read best on the surface itself: switch to the AI-error colouring (and back) automatically.
      const g = b.dataset.ghost as GhostMode;
      const patch: Parameters<typeof store.set>[0] = { ghost: g };
      if (g === "compare" && store.s.colorMode === "tissue") { patch.colorMode = "error"; this.autoError = true; }
      else if (g !== "compare" && this.autoError && store.s.colorMode === "error") { patch.colorMode = "tissue"; this.autoError = false; }
      store.set(patch);
    }));
    const sel = host.querySelector<HTMLSelectElement>('[data-act="color"]')!;
    sel.addEventListener("change", () => store.set({ colorMode: sel.value as ColorMode }));
    host.querySelectorAll<HTMLButtonElement>("[data-tgl]").forEach((b) => b.addEventListener("click", () => {
      const k = b.dataset.tgl as "showPlane" | "cutLung" | "showRight" | "showInterior" | "physics";
      store.set({ [k]: !store.s[k] } as never);
    }));
    host.querySelector('[data-act="touch"]')!.addEventListener("click", (e) => {
      const on = document.body.classList.toggle("touch-mode");
      (e.currentTarget as HTMLElement).setAttribute("aria-pressed", String(on));
      if (on && !store.s.physics) store.set({ physics: true });
    });
    host.querySelectorAll<HTMLButtonElement>("[data-cam]").forEach((b) => b.addEventListener("click", () =>
      this.vp.flyTo(b.dataset.cam as "front" | "side" | "top" | "plane", this.engine.fs.plane)));
    const sync = (): void => {
      const s = store.s;
      host.querySelectorAll<HTMLButtonElement>("[data-ghost]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.ghost === s.ghost)));
      host.querySelectorAll<HTMLButtonElement>("[data-tgl]").forEach((b) => b.setAttribute("aria-pressed", String(store.s[b.dataset.tgl as "physics"])));
      sel.value = s.colorMode;
    };
    store.on(["ghost", "colorMode", "showPlane", "cutLung", "showRight", "showInterior", "physics"], sync);
    sync();
  }

  update(fs: FrameState): void {
    const phase = fs.flowL > 15 ? "Inspiración" : fs.flowL < -15 ? "Espiración" : "Pausa";
    const phaseCls = fs.flowL > 15 ? "in" : fs.flowL < -15 ? "ex" : "pause";
    this.info.innerHTML = `
      <div class="hud-row"><span class="phase ${phaseCls}">${phase}</span><span class="split ${fs.split}" title="${SPLIT_LABEL[fs.split]}">${fs.split === "test" ? "PRUEBA" : fs.split === "train" ? "ENTRENAMIENTO" : fs.split === "val" ? "VALIDACIÓN" : "PURGA"}</span></div>
      <div class="hud-grid">
        <span>Volumen izq.</span><b>${fs.volumeL.toFixed(0)} ml</b>
        <span>Flujo izq.</span><b>${fs.flowL >= 0 ? "+" : ""}${fs.flowL.toFixed(0)} ml/s</b>
        <span>Volumen der.</span><b>${fs.volumeR.toFixed(0)} ml</b>
        <span>Diafragma (z)</span><b>${fs.domeSI.toFixed(1)} mm</b>
        ${fs.target ? `<span>Objetivo |u|</span><b>${Math.hypot(...fs.target.disp).toFixed(1)} mm</b>` : ""}
        ${fs.target?.err != null ? `<span>Error IA objetivo</span><b>${fs.target.err.toFixed(2)} mm</b>` : ""}
      </div>`;
    if (fs.split !== this.lastSplit) {
      this.lastSplit = fs.split;
      gsap.fromTo(this.info.querySelector(".split"), { scale: 1.12 }, { scale: 1, duration: 0.4, ease: "back.out(2)" });
    }
    // Colour bar for scalar modes.
    const s = store.s;
    const show = !!fs.leftScalar || s.ghost === "compare";
    this.colorbar.hidden = !show;
    if (show) {
      const label = fs.leftScalar ? fs.scalarLabel : "|x̂ − x| error del holograma (mm)";
      const [lo, hi] = fs.leftScalar ? fs.scalarRange : [0, 5];
      const div = fs.leftScalar ? fs.scalarDiverging : false;
      const grad = div
        ? "linear-gradient(90deg,#1757ac,#338ced,#4a4a4a,#eb6263,#b8282b)"
        : "linear-gradient(90deg,#0e3d7e,#1b64be,#519ced,#cce3fd)";
      const key = `${label}|${lo}|${hi}|${div}`;
      if (this.colorbar.dataset.key !== key) {
        this.colorbar.dataset.key = key;
        this.colorbar.innerHTML = `<div class="cb-label">${label}</div><div class="cb-bar" style="background:${grad}"></div>
          <div class="cb-ticks"><span>${lo}</span><span>${div ? 0 : ((lo + hi) / 2).toFixed(1)}</span><span>${hi}</span></div>`;
      }
    }
    // PCA mode explorer banner.
    this.modeBanner.hidden = s.modeExplorer < 0;
    if (s.modeExplorer >= 0) {
      this.modeBanner.querySelector(".mb-text")!.innerHTML = `Modo PCA ${s.modeExplorer + 1}: x = μ + a·s<sub>${s.modeExplorer + 1}</sub>·w<sub>${s.modeExplorer + 1}</sub>,
        a = ${fs.modeAmp >= 0 ? "+" : ""}${fs.modeAmp.toFixed(2)}`;
    }
  }
}
