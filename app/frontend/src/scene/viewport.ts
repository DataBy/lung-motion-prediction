import * as THREE from "three";
import gsap from "gsap";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import type { Dataset } from "../core/dataset";
import type { FrameState } from "../core/engine";
import { store } from "../core/store";
import { Subdivider, adjacency } from "../geometry/subdivision";
import { SoftTissue } from "../physics/softTissue";
import { makeTissueMaterial, makeHologramMaterial, makePlaneMaterial, makeDotTexture, RAMPS, type TissueUniforms } from "./materials";
import { COLORS } from "../ui/theme";

/** A dynamically deformed, Loop-subdivided surface. */
class LungSurface {
  readonly sub: Subdivider;
  readonly geom = new THREE.BufferGeometry();
  readonly mesh: THREE.Mesh;
  private readonly pos: THREE.BufferAttribute;
  private readonly scalar: THREE.BufferAttribute;

  constructor(faces: Uint32Array, readonly nCoarse: number, ref: Float32Array, material: THREE.Material, levels = 2) {
    this.sub = new Subdivider(faces, nCoarse, levels);
    const n = this.sub.nVerts;
    this.pos = new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage);
    this.scalar = new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
    const refFine = new Float32Array(n * 3);
    this.sub.apply(ref.subarray(0, nCoarse * 3), refFine);
    this.geom.setAttribute("position", this.pos);
    this.geom.setAttribute("aRef", new THREE.BufferAttribute(refFine, 3));
    this.geom.setAttribute("aScalar", this.scalar);
    this.geom.setIndex(new THREE.BufferAttribute(this.sub.faces, 1));
    this.mesh = new THREE.Mesh(this.geom, material);
    this.mesh.frustumCulled = false;
    this.setPositions(ref);
  }

  setPositions(coarse: ArrayLike<number>): void {
    this.sub.apply(coarse, this.pos.array as Float32Array);
    this.pos.needsUpdate = true;
    this.geom.computeVertexNormals();
    this.geom.computeBoundingSphere();
  }

  setScalars(coarse: Float32Array | null): void {
    if (!coarse) return;
    this.sub.apply(coarse, this.scalar.array as Float32Array, 1);
    this.scalar.needsUpdate = true;
  }
}

function fatLines(color: string, width: number, opts: Partial<{ dashed: boolean; opacity: number; depthTest: boolean }> = {}): LineSegments2 {
  const mat = new LineMaterial({
    color: new THREE.Color(color).getHex(), linewidth: width, transparent: true, opacity: opts.opacity ?? 1,
    dashed: opts.dashed ?? false, dashSize: 4, gapSize: 3, depthTest: opts.depthTest ?? true, worldUnits: false,
  });
  const l = new LineSegments2(new LineSegmentsGeometry(), mat);
  l.frustumCulled = false;
  return l;
}

function loopsToSegments(loops: Float32Array[]): Float32Array {
  let n = 0;
  for (const L of loops) n += L.length / 3;
  const out = new Float32Array(n * 6);
  let o = 0;
  for (const L of loops) {
    const m = L.length / 3;
    for (let i = 0; i < m; i++) {
      const j = (i + 1) % m;
      out.set(L.subarray(3 * i, 3 * i + 3), o); out.set(L.subarray(3 * j, 3 * j + 3), o + 3); o += 6;
    }
  }
  return out;
}

export class Viewport {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private readonly composer: EffectComposer;
  private readonly bloom: UnrealBloomPass;
  readonly content = new THREE.Group();   // data coordinates (mm), centred
  private readonly world = new THREE.Group();
  readonly left: LungSurface; readonly right: LungSurface; readonly ghost: LungSurface;
  private readonly leftU: TissueUniforms; private readonly rightU: TissueUniforms;
  private readonly ghostMat: THREE.ShaderMaterial;
  readonly tissueL: SoftTissue; readonly tissueR: SoftTissue;
  private readonly interior: THREE.Points;
  private readonly planeMesh: THREE.Mesh;
  private readonly cContour = fatLines(COLORS.observed, 2.6);
  private readonly cRight = fatLines(COLORS.contralateral, 1.8, { opacity: 0.8 });
  private readonly cPred = fatLines(COLORS.ai, 2.2, { dashed: true });
  private readonly cRef = fatLines(COLORS.reference, 1.4, { dashed: true, opacity: 0.8 });
  private readonly target: THREE.Mesh;
  private readonly targetHalo: THREE.Sprite;
  private readonly targetPred: THREE.Mesh;
  private readonly targetLink = fatLines(COLORS.ai, 1.6, { dashed: true });
  private readonly trail = fatLines(COLORS.target, 2.0, { opacity: 0.85 });
  private readonly sheet: THREE.Mesh;
  private readonly sheetGeom = new THREE.BufferGeometry();
  private sheetVersion = -1;
  private readonly clipPlane = new THREE.Plane();
  private readonly tmpL: Float32Array; private readonly tmpR: Float32Array;
  private readonly raycaster = new THREE.Raycaster();
  private grab: { lung: "L" | "R"; vertex: number; startWorld: THREE.Vector3; plane: THREE.Plane } | null = null;
  private time = 0;
  readonly triad: SVGSVGElement;

  constructor(readonly el: HTMLElement, readonly ds: Dataset) {
    const r = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance", alpha: false });
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.NeutralToneMapping;
    r.toneMappingExposure = 1.05;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    r.localClippingEnabled = true;
    el.appendChild(r.domElement);
    this.renderer = r;

    this.scene.background = makeBackdrop();
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.5;

    this.camera = new THREE.PerspectiveCamera(32, 1, 5, 6000);
    this.camera.position.set(300, 110, 720);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 160;
    this.controls.maxDistance = 1600;
    this.controls.target.set(0, 0, 0);

    // Lights: warm key with soft shadows, cool fill, warm rim (back-scatter), hemisphere ambience.
    const key = new THREE.DirectionalLight(0xfff0e4, 2.3);
    key.position.set(-320, 420, 420);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -260, right: 260, top: 260, bottom: -260, near: 50, far: 1600 });
    key.shadow.bias = -0.0006;
    key.shadow.normalBias = 1.2;
    const fill = new THREE.DirectionalLight(0xa9c1ff, 0.55); fill.position.set(420, -80, 260);
    const rim = new THREE.DirectionalLight(0xff8f80, 1.8); rim.position.set(60, 240, -520);
    const hemi = new THREE.HemisphereLight(0x8fa6c6, 0x2a1416, 0.35);
    this.scene.add(key, fill, rim, hemi);

    // Data → scene: (x, y, z) mm ↦ (x, z, −y) so the cranio-caudal axis points up; centred on the lungs.
    this.world.rotation.x = -Math.PI / 2;
    this.content.position.set(-ds.center[0], -ds.center[1], -ds.center[2]);
    this.world.add(this.content);
    this.scene.add(this.world);

    const lm = makeTissueMaterial("#ffffff"), rm = makeTissueMaterial("#f2ecec");
    this.leftU = lm.uniforms; this.rightU = rm.uniforms;
    this.left = new LungSurface(ds.leftFaces, ds.Ns, ds.refLeft, lm.material);
    this.right = new LungSurface(ds.rightFaces, ds.Nrs, ds.refRight, rm.material);
    this.ghostMat = makeHologramMaterial(COLORS.ai);
    this.ghost = new LungSurface(ds.leftFaces, ds.Ns, ds.refLeft, this.ghostMat, 1);
    for (const m of [this.left.mesh, this.right.mesh]) { m.castShadow = true; m.receiveShadow = true; }
    this.ghost.mesh.renderOrder = 5;
    this.content.add(this.left.mesh, this.right.mesh, this.ghost.mesh);

    this.tissueL = new SoftTissue(ds.Ns, adjacency(ds.leftFaces, ds.Ns), ds.refLeft);
    this.tissueR = new SoftTissue(ds.Nrs, adjacency(ds.rightFaces, ds.Nrs), ds.refRight);
    this.tmpL = new Float32Array(ds.Ns * 3); this.tmpR = new Float32Array(ds.Nrs * 3);

    // Interior grid points of the left lung (the model forecasts them too).
    const ig = new THREE.BufferGeometry();
    const nInt = ds.N - ds.Ns;
    ig.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nInt * 3), 3).setUsage(THREE.DynamicDrawUsage));
    ig.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nInt * 3), 3).setUsage(THREE.DynamicDrawUsage));
    this.interior = new THREE.Points(ig, new THREE.PointsMaterial({
      size: 5.5, sizeAttenuation: true, vertexColors: true, map: makeDotTexture(), transparent: true,
      depthWrite: false, alphaTest: 0.05,
    }));
    this.interior.frustumCulled = false;
    this.content.add(this.interior);

    // Slice plane, contours, reference/forecast contours.
    this.planeMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), makePlaneMaterial());
    this.planeMesh.renderOrder = 4;
    this.content.add(this.planeMesh, this.cContour, this.cRight, this.cPred, this.cRef);
    for (const l of [this.cContour, this.cPred]) l.renderOrder = 6;

    // Target (material point) with forecast marker and trail.
    this.target = new THREE.Mesh(new THREE.SphereGeometry(4.2, 32, 16),
      new THREE.MeshStandardMaterial({ color: COLORS.target, emissive: COLORS.target, emissiveIntensity: 1.6, roughness: 0.3 }));
    this.targetHalo = new THREE.Sprite(new THREE.SpriteMaterial({ map: makeDotTexture(), color: COLORS.target, transparent: true, opacity: 0.35, depthWrite: false }));
    this.targetHalo.scale.setScalar(22);
    this.targetPred = new THREE.Mesh(new THREE.SphereGeometry(5.2, 20, 12),
      new THREE.MeshBasicMaterial({ color: COLORS.ai, wireframe: true, transparent: true, opacity: 0.9 }));
    for (const o of [this.target, this.targetHalo, this.targetPred]) o.renderOrder = 8;
    this.content.add(this.target, this.targetHalo, this.targetPred, this.targetLink, this.trail);

    // Lagrangian (material) slice sheet.
    this.sheet = new THREE.Mesh(this.sheetGeom, new THREE.MeshBasicMaterial({
      vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.88, depthWrite: false,
    }));
    this.sheet.renderOrder = 7;
    this.sheet.frustumCulled = false;
    this.content.add(this.sheet);

    this.composer = new EffectComposer(r, new THREE.WebGLRenderTarget(1, 1, { samples: 4, type: THREE.HalfFloatType }));
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.32, 0.55, 0.86);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.triad = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    this.triad.classList.add("triad");
    this.triad.setAttribute("viewBox", "-40 -40 80 80");
    el.appendChild(this.triad);

    this.bindInteraction();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
  }

  resize(): void {
    const w = Math.max(1, this.el.clientWidth), h = Math.max(1, this.el.clientHeight);
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    const res = new THREE.Vector2(w, h);
    for (const l of [this.cContour, this.cRight, this.cPred, this.cRef, this.targetLink, this.trail]) {
      (l.material as LineMaterial).resolution.copy(res);
    }
  }

  // ------------------------------------------------------------------ camera presets
  flyTo(view: "front" | "side" | "top" | "plane", plane?: FrameState["plane"]): void {
    const d = this.camera.position.distanceTo(this.controls.target);
    let dir = new THREE.Vector3(0, 0.08, 1);
    if (view === "side") dir.set(1, 0.08, 0);
    if (view === "top") dir.set(0, 1, 0.001);
    if (view === "plane" && plane) {
      dir = new THREE.Vector3(...plane.n).applyQuaternion(this.world.quaternion);
      if (dir.dot(this.camera.position) < 0) dir.negate();
    }
    const to = dir.normalize().multiplyScalar(Math.max(d, 520));
    gsap.to(this.camera.position, { x: to.x, y: to.y, z: to.z, duration: 1.1, ease: "power3.inOut", onUpdate: () => this.camera.lookAt(this.controls.target) });
    gsap.to(this.controls.target, { x: 0, y: 0, z: 0, duration: 1.1, ease: "power3.inOut" });
  }

  // ------------------------------------------------------------------ interaction: touch the tissue
  private toData(v: THREE.Vector3): [number, number, number] {
    // inverse of the world rotation (rotation only): scene (X, Y, Z) → data (X, −Z, Y)
    return [v.x, -v.z, v.y];
  }

  private bindInteraction(): void {
    const dom = this.renderer.domElement;
    const ndc = new THREE.Vector2();
    const setRay = (e: PointerEvent): void => {
      const rect = dom.getBoundingClientRect();
      ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
    };
    const pick = (): { lung: "L" | "R"; point: THREE.Vector3; vertex: number; normal: THREE.Vector3 } | null => {
      const meshes = [this.left.mesh, ...(this.right.mesh.visible ? [this.right.mesh] : [])];
      const hit = this.raycaster.intersectObjects(meshes, false)[0];
      if (!hit || !hit.face) return null;
      const lung = hit.object === this.left.mesh ? "L" : "R";
      const local = this.content.worldToLocal(hit.point.clone());
      const n = lung === "L" ? this.ds.Ns : this.ds.Nrs;
      const coarse = lung === "L" ? this.tmpL : this.tmpR;
      let best = 0, bd = Infinity;
      for (let i = 0; i < n; i++) {
        const d = (coarse[3 * i] - local.x) ** 2 + (coarse[3 * i + 1] - local.y) ** 2 + (coarse[3 * i + 2] - local.z) ** 2;
        if (d < bd) { bd = d; best = i; }
      }
      const normal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
      return { lung, point: hit.point.clone(), vertex: best, normal };
    };
    dom.addEventListener("pointerdown", (e) => {
      if (!store.s.physics || e.button !== 0 || !(e.shiftKey || document.body.classList.contains("touch-mode"))) return;
      setRay(e);
      const p = pick();
      if (!p) return;
      e.preventDefault();
      this.controls.enabled = false;
      dom.setPointerCapture(e.pointerId);
      const camDir = new THREE.Vector3();
      this.camera.getWorldDirection(camDir);
      this.grab = { lung: p.lung, vertex: p.vertex, startWorld: p.point, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, p.point) };
      (p.lung === "L" ? this.tissueL : this.tissueR).beginGrab(p.vertex);
      dom.classList.add("grabbing");
    });
    dom.addEventListener("pointermove", (e) => {
      if (!this.grab) return;
      setRay(e);
      const q = new THREE.Vector3();
      if (!this.raycaster.ray.intersectPlane(this.grab.plane, q)) return;
      const d = q.sub(this.grab.startWorld);
      if (d.length() > 60) d.setLength(60);
      (this.grab.lung === "L" ? this.tissueL : this.tissueR).dragTo(this.toData(d));
    });
    const end = (e: PointerEvent): void => {
      if (!this.grab) return;
      (this.grab.lung === "L" ? this.tissueL : this.tissueR).endGrab();
      this.grab = null;
      this.controls.enabled = true;
      if (dom.hasPointerCapture(e.pointerId)) dom.releasePointerCapture(e.pointerId);
      dom.classList.remove("grabbing");
    };
    dom.addEventListener("pointerup", end);
    dom.addEventListener("pointercancel", end);
    dom.addEventListener("dblclick", (e) => {
      if (!store.s.physics) return;
      setRay(e as unknown as PointerEvent);
      const p = pick();
      if (!p) return;
      const n = this.toData(p.normal);
      (p.lung === "L" ? this.tissueL : this.tissueR).impulse(p.vertex, [-n[0], -n[1], -n[2]], 260);
    });
  }

  // ------------------------------------------------------------------ per-frame update
  render(fs: FrameState, dtReal: number): void {
    const s = store.s, ds = this.ds;
    this.time += dtReal;

    // Soft-tissue layer (visual only) on top of the measured surfaces.
    if (s.physics) {
      this.tissueL.step(dtReal, s.stiffness, s.damping, s.coupling);
      this.tissueR.step(dtReal, s.stiffness, s.damping, s.coupling);
    } else { this.tissueL.reset(); this.tissueR.reset(); }
    for (let i = 0; i < ds.Ns * 3; i++) this.tmpL[i] = fs.left[i] + this.tissueL.offs[i];
    for (let i = 0; i < ds.Nrs * 3; i++) this.tmpR[i] = fs.right[i] + this.tissueR.offs[i];
    this.left.setPositions(this.tmpL);
    this.right.mesh.visible = s.showRight;
    if (s.showRight) this.right.setPositions(this.tmpR);

    // Colour modes.
    for (const [u, sc, lung] of [[this.leftU, fs.leftScalar, this.left], [this.rightU, fs.rightScalar, this.right]] as const) {
      u.uMode.value = sc ? 1 : 0;
      if (sc) {
        lung.setScalars(sc);
        u.uRamp.value = fs.scalarDiverging ? RAMPS.diverging : RAMPS.sequential;
        u.uRange.value.set(fs.scalarRange[0], fs.scalarRange[1]);
      }
    }

    // Forecast hologram.
    const gu = this.ghostMat.uniforms;
    gu.uTime.value = this.time;
    this.ghost.mesh.visible = !!fs.ghost;
    if (fs.ghost) {
      this.ghost.setPositions(fs.ghost);
      gu.uMode.value = fs.ghostScalar ? 1 : 0;
      if (fs.ghostScalar) { this.ghost.setScalars(fs.ghostScalar); gu.uRange.value.set(0, 5); gu.uRamp.value = RAMPS.sequential; }
    }

    // Interior points coloured by displacement magnitude from the reference.
    this.interior.visible = s.showInterior;
    if (s.showInterior) {
      const pa = this.interior.geometry.getAttribute("position") as THREE.BufferAttribute;
      const ca = this.interior.geometry.getAttribute("color") as THREE.BufferAttribute;
      const c = new THREE.Color();
      for (let i = ds.Ns, j = 0; i < ds.N; i++, j++) {
        const x = fs.left[3 * i], y = fs.left[3 * i + 1], z = fs.left[3 * i + 2];
        pa.setXYZ(j, x, y, z);
        const m = Math.hypot(x - ds.refLeft[3 * i], y - ds.refLeft[3 * i + 1], z - ds.refLeft[3 * i + 2]);
        c.set(COLORS.ramp(m / 18));
        ca.setXYZ(j, c.r, c.g, c.b);
      }
      pa.needsUpdate = true; ca.needsUpdate = true;
    }

    // Plane: basis (e1, e2, n) at origin o, sized to the lungs.
    const p = fs.plane;
    this.planeMesh.visible = s.showPlane;
    const m4 = new THREE.Matrix4().makeBasis(new THREE.Vector3(...p.e1), new THREE.Vector3(...p.e2), new THREE.Vector3(...p.n));
    m4.setPosition(...p.o);
    const size = 1.25 * Math.max(ds.bboxMax[0] - ds.bboxMin[0], ds.bboxMax[1] - ds.bboxMin[1], ds.bboxMax[2] - ds.bboxMin[2]);
    m4.multiply(new THREE.Matrix4().makeScale(size, size, 1));
    this.planeMesh.matrixAutoUpdate = false;
    this.planeMesh.matrix.copy(m4);
    this.planeMesh.matrixWorldNeedsUpdate = true;
    (this.planeMesh.material as THREE.ShaderMaterial).uniforms.uSize.value = size;

    setSegments(this.cContour, loopsToSegments(fs.contour.loops3));
    setSegments(this.cRight, s.showRight ? loopsToSegments(fs.contourRight.loops3) : new Float32Array());
    setSegments(this.cRef, loopsToSegments(fs.contourRef.loops3), true);
    setSegments(this.cPred, fs.contourPred ? loopsToSegments(fs.contourPred.loops3) : new Float32Array(), true);

    // Cut-away: clip the half-space on the camera side of the plane.
    const clip = s.cutLung ? [this.clipPlane] : [];
    if (s.cutLung) {
      this.content.updateMatrixWorld();
      this.clipPlane.set(new THREE.Vector3(...p.n), -p.d).applyMatrix4(this.content.matrixWorld);
      const camSide = this.clipPlane.distanceToPoint(this.camera.position) > 0;
      if (camSide) this.clipPlane.negate();
    }
    for (const mat of [this.left.mesh.material, this.right.mesh.material, this.ghostMat] as THREE.Material[]) mat.clippingPlanes = clip;

    // Target.
    const T = fs.target;
    this.target.visible = this.targetHalo.visible = !!T;
    this.targetPred.visible = !!T?.pred;
    if (T) {
      this.target.position.set(...T.pos);
      this.targetHalo.position.set(...T.pos);
      this.targetHalo.material.opacity = 0.28 + 0.1 * Math.sin(this.time * 3);
      if (T.pred) {
        this.targetPred.position.set(...T.pred);
        this.targetPred.rotation.y += dtReal * 0.8;
        setSegments(this.targetLink, Float32Array.of(...T.pos, ...T.pred), true);
      } else setSegments(this.targetLink, new Float32Array());
      // Trail: last 6 s of the observed trajectory.
      const k1 = Math.floor(fs.f), k0 = Math.max(0, k1 - Math.round(6 / ds.dt));
      const seg: number[] = [];
      for (let k = k0; k < k1; k++) seg.push(...T.obs.subarray(3 * k, 3 * k + 3), ...T.obs.subarray(3 * k + 3, 3 * k + 6));
      if (k1 >= 0 && k1 < ds.T) seg.push(...T.obs.subarray(3 * k1, 3 * k1 + 3), ...T.pos);
      setSegments(this.trail, Float32Array.from(seg));
    } else { setSegments(this.targetLink, new Float32Array()); setSegments(this.trail, new Float32Array()); }

    // Material (Lagrangian) slice sheet, coloured by out-of-plane displacement w.
    const M = fs.material;
    this.sheet.visible = !!M && s.sliceMode === "material";
    if (M && this.sheet.visible) {
      if (this.sheetVersion !== fs.planeVersion) {
        this.sheetVersion = fs.planeVersion;
        this.sheetGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(M.cur3.length), 3).setUsage(THREE.DynamicDrawUsage));
        this.sheetGeom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(M.cur3.length), 3).setUsage(THREE.DynamicDrawUsage));
        this.sheetGeom.setIndex(new THREE.BufferAttribute(M.tris, 1));
      }
      const pa = this.sheetGeom.getAttribute("position") as THREE.BufferAttribute;
      const ca = this.sheetGeom.getAttribute("color") as THREE.BufferAttribute;
      (pa.array as Float32Array).set(M.cur3);
      const c = new THREE.Color();
      for (let i = 0; i < M.cur2.length / 3; i++) {
        c.set(COLORS.diverge(M.cur2[3 * i + 2] / 12));
        ca.setXYZ(i, c.r, c.g, c.b);
      }
      pa.needsUpdate = true; ca.needsUpdate = true;
      this.sheetGeom.computeBoundingSphere();
    }

    this.controls.update();
    this.updateTriad();
    this.composer.render();
  }

  private updateTriad(): void {
    const q = this.camera.quaternion.clone().invert();
    const axes: [string, THREE.Vector3, string][] = [
      ["x", new THREE.Vector3(1, 0, 0), "#eb6263"], ["y", new THREE.Vector3(0, 0, -1), "#0aac23"], ["z", new THREE.Vector3(0, 1, 0), "#338ced"],
    ];
    const parts = axes.map(([name, v, col]) => {
      const p = v.clone().applyQuaternion(q); // v is the data axis expressed in scene space
      return { name, col, x: p.x * 26, y: -p.y * 26, z: p.z };
    }).sort((a, b) => a.z - b.z);
    this.triad.innerHTML = parts.map((p) =>
      `<line x1="0" y1="0" x2="${p.x.toFixed(1)}" y2="${p.y.toFixed(1)}" stroke="${p.col}" stroke-width="2.2" stroke-linecap="round"/>` +
      `<text x="${(p.x * 1.28).toFixed(1)}" y="${(p.y * 1.28 + 3.5).toFixed(1)}" fill="${p.col}" font-size="10" text-anchor="middle" font-weight="600">${p.name}</text>`).join("");
  }
}

function setSegments(l: LineSegments2, seg: Float32Array, dashed = false): void {
  const g = l.geometry as LineSegmentsGeometry;
  l.visible = seg.length >= 6;
  if (!l.visible) return;
  g.setPositions(seg);
  if (dashed) l.computeLineDistances();
}

function makeBackdrop(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = 16; c.height = 512;
  const g = c.getContext("2d")!;
  const grd = g.createLinearGradient(0, 0, 0, 512);
  grd.addColorStop(0, "#151a22");
  grd.addColorStop(0.55, "#0c0f14");
  grd.addColorStop(1, "#07080b");
  g.fillStyle = grd;
  g.fillRect(0, 0, 16, 512);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
