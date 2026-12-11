import "@fontsource-variable/inter";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/600.css";
import "./styles.css";
import gsap from "gsap";
import { fetchBlob, fetchMeta, type Meta } from "./core/api";
import { Dataset } from "./core/dataset";
import { Engine } from "./core/engine";
import { store } from "./core/store";
import { Viewport } from "./scene/viewport";
import { Timeline } from "./ui/timeline";
import { SlicePanel } from "./ui/slicePanel";
import { CoordsPanel } from "./ui/coordsPanel";
import { MathWindow } from "./ui/mathWindow";
import { Hud } from "./ui/hud";
import { icon } from "./ui/icons";

const BLOBS = ["left_positions", "right_positions", "left_faces", "right_faces", "pca_mean", "pca_components",
  "coeffs", "pred_dc", "errors", "vde", "signals"] as const;

function layout(meta: Meta): void {
  const c = meta.config.model;
  document.querySelector<HTMLDivElement>("#app")!.innerHTML = `
    <header class="topbar">
      <div class="brand">
        <svg class="logo" viewBox="0 0 32 32" aria-hidden="true"><path d="M15 6c0 6-1 8-4 10s-6 4-6 8 3 3 5 2 5-3 5-8V6z" fill="#d98a87"/><path d="M17 6c0 6 1 8 4 10s6 4 6 8-3 3-5 2-5-3-5-8V6z" fill="#b8676c"/><path d="M15 4h2v8h-2z" fill="#e8ebef"/></svg>
        <div><b>Pulmón 4D</b><small>Predicción de movimiento respiratorio</small></div>
      </div>
      <div class="model-badges">
        <span class="badge">${meta.metadata.subject_id} · pulmón izq. · fold ${meta.metadata.fold}</span>
        <span class="badge">PCA-${meta.n_components} → ${c.num_layers}×LSTM(${c.hidden_dim}) → MLP</span>
        <span class="badge">ONNX Runtime · ${meta.onnx_providers[0]?.replace("ExecutionProvider", "") ?? "CPU"}</span>
        <span class="badge warn" title="research_only = true · clinical_validation = false">Solo investigación · no clínico</span>
      </div>
      <div class="top-actions">
        <button class="btn" data-act="about">${icon("info", 16)}<span>Modelo</span></button>
        <button class="btn primary" data-act="math" aria-pressed="false">${icon("sigma", 16)}<span>Proceso matemático</span><kbd>M</kbd></button>
      </div>
    </header>
    <main class="stage">
      <section class="viewport" aria-label="Vista 3D de los pulmones"></section>
      <aside class="side">
        <section class="panel slice-panel"></section>
        <section class="panel coords-panel"></section>
      </aside>
    </main>
    <footer class="timeline"></footer>
    <dialog class="about"></dialog>`;
}

function aboutDialog(meta: Meta): void {
  const d = document.querySelector<HTMLDialogElement>("dialog.about")!;
  const lim = meta.contract.limitations.map((l) => `<li>${l}</li>`).join("");
  const m = meta.metrics.models;
  d.innerHTML = `
    <form method="dialog">
      <header><h2>Modelo y alcance</h2><button class="btn icon-btn ghost" aria-label="Cerrar">${icon("close", 16)}</button></header>
      <p><b>${meta.metadata.model_version ?? meta.contract.model_version}</b> · secuencia <code>${meta.metadata.sequence_id}</code> ·
      entrenado con ${meta.config.windows.input_steps} cuadros de entrada y ${meta.config.windows.prediction_steps} de salida
      (Δt = ${meta.time_step_s.toFixed(4)} s). Generalización: ${meta.metadata.generalisation_scope}.</p>
      <p>RMSE en prueba (+${(4 * meta.time_step_s).toFixed(2)} s): PCA-LSTM <b>${m.pca_lstm.rmse[3].toFixed(2)} mm</b> ·
      persistencia ${m.persistence.rmse[3].toFixed(2)} mm · velocidad constante ${m.constant_velocity.rmse[3].toFixed(2)} mm.</p>
      <h3>Limitaciones declaradas en el contrato del artefacto</h3><ul>${lim}</ul>
      <h3>Qué es real y qué es visual</h3>
      <ul><li>Mallas, movimiento, volúmenes y cortes: datos 4D-RM medidos (MRI1), interpolados en el tiempo.</li>
      <li>Predicciones: el modelo ONNX exportado, ejecutado por el motor <code>LungMotionPredictor</code> del proyecto.</li>
      <li>Textura del tejido, brillo y la capa elástica interactiva: representación visual, no anatomía del paciente.</li>
      <li>Ejes: x lateral (pulmón izquierdo en +x), z cráneo-caudal (+ superior); el signo de y no está verificado en el conjunto de datos.</li></ul>
    </form>`;
}

function showLoader(): { progress: (f: number, msg?: string) => void; done: () => Promise<void>; fail: (e: unknown) => void } {
  const el = document.createElement("div");
  el.className = "loader";
  el.innerHTML = `<div class="loader-card"><div class="loader-title">Cargando secuencia 4D y modelo…</div>
    <div class="bar"><i></i></div><div class="loader-msg muted">conectando con el servidor</div></div>`;
  document.body.appendChild(el);
  const bar = el.querySelector<HTMLElement>(".bar i")!, msg = el.querySelector<HTMLElement>(".loader-msg")!;
  return {
    progress: (f, m) => { bar.style.transform = `scaleX(${Math.min(1, f)})`; if (m) msg.textContent = m; },
    done: () => new Promise((res) => gsap.to(el, { opacity: 0, duration: 0.5, delay: 0.15, onComplete: () => { el.remove(); res(); } })),
    fail: (e) => { msg.textContent = `Error: ${(e as Error).message}. ¿Está corriendo el backend?`; el.classList.add("error"); },
  };
}

async function boot(): Promise<void> {
  const loader = showLoader();
  try {
    const meta = await fetchMeta();
    const total = BLOBS.reduce((s, n) => s + meta.blobs[n].bytes, 0);
    let loaded = 0;
    const bufs = await Promise.all(BLOBS.map((n) => fetchBlob(n, (b) => {
      loaded += b;
      loader.progress(loaded / total, `${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB · mallas, base PCA y predicciones`);
    })));
    const f32 = (i: number): Float32Array => new Float32Array(bufs[i]);
    const u32 = (i: number): Uint32Array => Uint32Array.from(new Int32Array(bufs[i]));
    const ds = new Dataset(meta, f32(0), f32(1), u32(2), u32(3), f32(4), f32(5), f32(6), f32(7), f32(8), f32(9), f32(10));
    loader.progress(1, "construyendo geometría (subdivisión de Loop, operadores de corte)…");
    await new Promise((r) => setTimeout(r, 30));

    layout(meta);
    aboutDialog(meta);
    const engine = new Engine(ds);
    const vpEl = document.querySelector<HTMLElement>(".viewport")!;
    const viewport = new Viewport(vpEl, ds);
    const hud = new Hud(vpEl, engine, viewport);
    const timeline = new Timeline(document.querySelector(".timeline")!, ds);
    const slice = new SlicePanel(document.querySelector(".slice-panel")!, ds, engine);
    const coords = new CoordsPanel(document.querySelector(".coords-panel")!, ds, engine);
    const math = new MathWindow(document.body, ds, engine);

    const mathBtn = document.querySelector<HTMLButtonElement>('[data-act="math"]')!;
    mathBtn.addEventListener("click", () => store.set({ mathOpen: !store.s.mathOpen }));
    store.on(["mathOpen"], (s) => mathBtn.setAttribute("aria-pressed", String(s.mathOpen)));
    document.querySelector('[data-act="about"]')!.addEventListener("click", () => document.querySelector<HTMLDialogElement>("dialog.about")!.showModal());

    // A mouse click leaves focus on the button; drop it so Space/arrows go to the player, not the button.
    document.addEventListener("click", (e) => {
      if (e.detail > 0 && (e.target as HTMLElement).closest("button")) (document.activeElement as HTMLElement | null)?.blur();
    });
    window.addEventListener("keydown", (e) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (tag === "BUTTON" && (e.key === " " || e.key === "Enter")) return; // keyboard activation of the focused control
      if ((e.target as HTMLElement).closest("dialog[open]")) return;
      if (e.key === " ") { e.preventDefault(); store.set({ playing: !store.s.playing }); }
      else if (e.key === "ArrowRight" && !e.altKey) timeline.step(1);
      else if (e.key === "ArrowLeft" && !e.altKey) timeline.step(-1);
      else if (e.key === "m" || e.key === "M") store.set({ mathOpen: !store.s.mathOpen });
      else if (e.key === "c" || e.key === "C") store.set({ cutLung: !store.s.cutLung });
      else if (["1", "2", "3", "4"].includes(e.key)) store.set({ horizon: Number(e.key) });
      else if (e.key === "f" || e.key === "F") viewport.flyTo("front");
    });

    await loader.done();
    gsap.from(".topbar, .side .panel, .timeline", { opacity: 0, y: 10, stagger: 0.06, duration: 0.5, ease: "power2.out" });
    gsap.from(viewport.camera.position, { z: 1100, y: 260, duration: 1.8, ease: "power3.out" });

    let last = performance.now(), slow = 0;
    const loop = (now: number): void => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (store.s.playing && store.s.modeExplorer < 0) {
        let f = store.s.frame + (dt * store.s.speed) / ds.dt;
        if (f > ds.T - 1) f = ds.Tin - 1;
        store.set({ frame: f });
      }
      const fs = engine.update();
      viewport.render(fs, dt);
      slice.draw(fs);
      timeline.draw();
      hud.update(fs);
      slow += dt;
      if (slow > 0.12) {
        slow = 0;
        coords.update(fs);
        slice.updateChips(fs);
        math.tick(fs);
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    Object.assign(window, { __lmp: { store, engine, viewport, ds } }); // debugging handle
  } catch (e) {
    console.error(e);
    loader.fail(e);
  }
}

boot();
