// Materials: physically based lung tissue with procedural detail in material coordinates
// (the texture is attached to the tissue, so it deforms with it instead of swimming), the
// AI-forecast "hologram", the slice plane and colour ramps for scalar fields.
import * as THREE from "three";

const NOISE_GLSL = /* glsl */ `
vec3 lmp_hash3(vec3 p) {
  p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
  return fract(sin(p) * 43758.5453123);
}
// Cellular noise: returns (F1, F2) distances to the two nearest feature points.
vec2 lmp_worley(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  float d1 = 8.0, d2 = 8.0;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 g = vec3(float(x), float(y), float(z));
    vec3 o = lmp_hash3(i + g);
    vec3 r = g + o - f;
    float d = dot(r, r);
    if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
  }
  return sqrt(vec2(d1, d2));
}
float lmp_vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = lmp_hash3(i).x, n100 = lmp_hash3(i + vec3(1,0,0)).x, n010 = lmp_hash3(i + vec3(0,1,0)).x, n110 = lmp_hash3(i + vec3(1,1,0)).x;
  float n001 = lmp_hash3(i + vec3(0,0,1)).x, n101 = lmp_hash3(i + vec3(1,0,1)).x, n011 = lmp_hash3(i + vec3(0,1,1)).x, n111 = lmp_hash3(i + vec3(1,1,1)).x;
  return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y), mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}
float lmp_fbm(vec3 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 4; i++) { s += a * lmp_vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return s;
}
vec3 lmp_perturb(vec3 surf_pos, vec3 surf_norm, vec2 dHdxy, float faceDir) {
  vec3 sx = dFdx(surf_pos), sy = dFdy(surf_pos);
  vec3 r1 = cross(sy, surf_norm), r2 = cross(surf_norm, sx);
  float det = dot(sx, r1) * faceDir;
  vec3 grad = sign(det) * (dHdxy.x * r1 + dHdxy.y * r2);
  return normalize(abs(det) * surf_norm - grad);
}
`;

export interface TissueUniforms {
  uMode: { value: number };          // 0 = realistic tissue, 1 = scalar field
  uRamp: { value: THREE.Texture };
  uRange: { value: THREE.Vector2 };
  uBump: { value: number };
  uSSS: { value: number };
  uTint: { value: THREE.Color };
}

export function makeRampTexture(stops: [number, string][]): THREE.DataTexture {
  const W = 256, data = new Uint8Array(W * 4);
  const cols = stops.map(([t, hex]) => [t, new THREE.Color(hex)] as const);
  for (let i = 0; i < W; i++) {
    const t = i / (W - 1);
    let j = 0;
    while (j < cols.length - 2 && t > cols[j + 1][0]) j++;
    const [t0, c0] = cols[j], [t1, c1] = cols[j + 1];
    const c = c0.clone().lerp(c1, Math.min(1, Math.max(0, (t - t0) / (t1 - t0 || 1))));
    data.set([Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255), 255], i * 4);
  }
  const tex = new THREE.DataTexture(data, W, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

// Sequential (one hue, dark → light on the dark surface) and diverging (blue ↔ neutral ↔ red).
export const RAMPS = {
  sequential: makeRampTexture([[0, "#0e3d7e"], [0.35, "#1b64be"], [0.65, "#519ced"], [1, "#cce3fd"]]),
  diverging: makeRampTexture([[0, "#1757ac"], [0.25, "#338ced"], [0.5, "#4a4a4a"], [0.75, "#eb6263"], [1, "#b8282b"]]),
};

export function makeTissueMaterial(tint = "#ffffff"): { material: THREE.MeshPhysicalMaterial; uniforms: TissueUniforms } {
  const uniforms: TissueUniforms = {
    uMode: { value: 0 },
    uRamp: { value: RAMPS.sequential },
    uRange: { value: new THREE.Vector2(0, 1) },
    uBump: { value: 1.0 },
    uSSS: { value: 0.55 },
    uTint: { value: new THREE.Color(tint) },
  };
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.5,
    metalness: 0.0,
    clearcoat: 0.42,
    clearcoatRoughness: 0.3,
    sheen: 0.55,
    sheenRoughness: 0.55,
    sheenColor: new THREE.Color("#ff9d96"),
    specularIntensity: 0.55,
    ior: 1.38,
    side: THREE.DoubleSide,
    vertexColors: false,
  });
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\nattribute vec3 aRef;\nattribute float aScalar;\nvarying vec3 vRef;\nvarying float vScalar;`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>\nvRef = aRef;\nvScalar = aScalar;`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\nuniform int uMode;\nuniform sampler2D uRamp;\nuniform vec2 uRange;\nuniform float uBump;\nuniform float uSSS;\nuniform vec3 uTint;\nvarying vec3 vRef;\nvarying float vScalar;\n${NOISE_GLSL}\nfloat lmpSepta; float lmpMott; float lmpFine;`)
      .replace("#include <color_fragment>", `#include <color_fragment>
        {
          vec2 F = lmp_worley(vRef * 0.072);                               // secondary lobules ~1.4 cm
          float brk = smoothstep(0.30, 0.66, lmp_fbm(vRef * 0.09 + 1.3));    // septa fade in and out
          lmpSepta = (1.0 - smoothstep(0.006, 0.055, F.y - F.x)) * mix(0.25, 1.0, brk);
          lmpMott = lmp_fbm(vRef * 0.11);
          lmpFine = lmp_fbm(vRef * 0.55 + 3.7);
          float speck = smoothstep(0.74, 0.88, lmp_fbm(vRef * 0.75 + 9.2)) * (0.25 + 0.75 * lmpSepta);
          // Linear-space albedo: pale salmon pink, deeper red mottling, faint anthracotic septa and specks.
          vec3 base = mix(vec3(0.60, 0.18, 0.18), vec3(0.82, 0.37, 0.35), smoothstep(0.25, 0.75, lmpMott));
          base = mix(base, vec3(0.46, 0.10, 0.12), 0.38 * smoothstep(0.55, 0.85, lmpFine));
          base = mix(base, vec3(0.18, 0.08, 0.10), 0.52 * lmpSepta);
          base = mix(base, vec3(0.07, 0.055, 0.065), 0.6 * speck);
          base *= uTint;
          if (uMode == 1) {
            float t = clamp((vScalar - uRange.x) / max(uRange.y - uRange.x, 1e-6), 0.0, 1.0);
            base = texture2D(uRamp, vec2(t, 0.5)).rgb * (1.0 - 0.22 * lmpSepta);
          }
          if (!gl_FrontFacing) base = uMode == 1 ? base * 0.55 : vec3(0.30, 0.04, 0.06) * (0.7 + 0.6 * lmpFine);   // cut parenchyma
          diffuseColor.rgb = base;
        }`)
      .replace("#include <roughnessmap_fragment>", `#include <roughnessmap_fragment>\nroughnessFactor = clamp(mix(0.30, 0.56, lmpFine) + 0.12 * lmpSepta, 0.05, 1.0);`)
      .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
        {
          float hgt = -0.65 * lmpSepta + 0.32 * lmpFine + 0.25 * lmpMott;
          vec2 dH = vec2(dFdx(hgt), dFdy(hgt)) * uBump * 1.4;
          normal = lmp_perturb(-vViewPosition, normal, dH, faceDirection);
        }`)
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
        {
          // Cheap subsurface approximation: light bleeding through thin tissue near grazing angles.
          float ndv = abs(dot(normalize(normal), normalize(vViewPosition)));
          float rim = pow(1.0 - ndv, 2.6);
          vec3 sssCol = uMode == 1 ? diffuseColor.rgb * 0.35 : vec3(0.55, 0.06, 0.07);
          totalEmissiveRadiance += uSSS * rim * sssCol * (gl_FrontFacing ? 1.0 : 0.25);
        }`);
  };
  material.customProgramCacheKey = () => "lmp-tissue-v4";
  return { material, uniforms };
}

export function makeHologramMaterial(color = "#338ced"): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(color) },
      uOpacity: { value: 0.85 },
      uTime: { value: 0 },
      uMode: { value: 0 },
      uRamp: { value: RAMPS.sequential },
      uRange: { value: new THREE.Vector2(0, 5) },
    },
    vertexShader: /* glsl */ `
      #include <clipping_planes_pars_vertex>
      attribute float aScalar;
      varying vec3 vN; varying vec3 vV; varying float vS; varying float vY;
      void main() {
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal); vV = -mvPosition.xyz; vS = aScalar;
        vY = (modelMatrix * vec4(position, 1.0)).y;
        gl_Position = projectionMatrix * mvPosition;
        #include <clipping_planes_vertex>
      }`,
    fragmentShader: /* glsl */ `
      #include <clipping_planes_pars_fragment>
      uniform vec3 uColor; uniform float uOpacity; uniform float uTime; uniform int uMode;
      uniform sampler2D uRamp; uniform vec2 uRange;
      varying vec3 vN; varying vec3 vV; varying float vS; varying float vY;
      void main() {
        #include <clipping_planes_fragment>
        float fres = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);
        float scan = 0.5 + 0.5 * sin(vY * 0.9 - uTime * 2.4);
        vec3 col = uColor;
        if (uMode == 1) col = texture2D(uRamp, vec2(clamp((vS - uRange.x) / max(uRange.y - uRange.x, 1e-6), 0.0, 1.0), 0.5)).rgb;
        float a = uOpacity * (0.05 + 0.95 * fres) * (0.82 + 0.18 * scan);
        gl_FragColor = vec4(col * (0.55 + 1.5 * fres), a);
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    clipping: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
}

export function makePlaneMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: { uSize: { value: 300 }, uOpacity: { value: 1 }, uColor: { value: new THREE.Color("#dfe6f0") } },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform float uSize; uniform float uOpacity; uniform vec3 uColor; varying vec2 vUv;
      float gridLine(vec2 p, float spacing, float w) {
        vec2 g = abs(fract(p / spacing - 0.5) - 0.5) / fwidth(p / spacing);
        return 1.0 - min(min(g.x, g.y) / w, 1.0);
      }
      void main() {
        vec2 p = (vUv - 0.5) * uSize;
        float minor = gridLine(p, 10.0, 1.0) * 0.10;
        float major = gridLine(p, 50.0, 1.2) * 0.22;
        vec2 e = min(vUv, 1.0 - vUv);
        float edge = 1.0 - smoothstep(0.0, 0.006, min(e.x, e.y));
        float fade = smoothstep(0.0, 0.12, min(e.x, e.y));
        float a = (0.035 + max(minor, major)) * fade + edge * 0.55;
        gl_FragColor = vec4(uColor, a * uOpacity);
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

/** Round, soft sprite for point clouds. */
export function makeDotTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.55, "rgba(255,255,255,0.9)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
