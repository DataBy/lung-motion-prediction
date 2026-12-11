# Pulmón 4D: visor del modelo de movimiento pulmonar

Aplicación web dockerizada que carga el modelo exportado del proyecto
(`artifacts/exports/lung-motion-prediction/v0.1.0+MRI1_EE_left.f0`, PCA-16 → 2×LSTM(128) → MLP en ONNX)
y muestra en Chrome (WebGL2 / Canvas 2D):

- **Animación 3D de los pulmones** (Three.js): mallas 4D-RM reales interpoladas en el tiempo (Catmull–Rom C¹),
  superficie subdividida (Loop ×2) con material de tejido procedural (lóbulos secundarios, moteado, brillo pleural,
  dispersión subsuperficial aproximada), sombras, bloom, y una **capa elástica interactiva** (masa-resorte con
  acoplamiento de membrana) que puedes estirar con el ratón. El holograma azul es la predicción de la IA.
- **Corte 2D**: un plano (axial, coronal, sagital u oblicuo) atraviesa el pulmón; ves cómo el contorno, su área, su
  centroide, sus bordes y un punto objetivo **cambian de coordenadas** con la respiración, junto con la predicción
  de la IA y lo que realmente ocurrió. Modo *material*: sigue los puntos de tejido (flechas de desplazamiento).
- **Tabla y gráficas de coordenadas** (x, y, z ahora · desplazamiento · predicción · error) y una línea de tiempo
  con volumen, error IA vs. persistencia y las particiones de entrenamiento/validación/prueba.
- **Ventana «Proceso matemático»** (tecla **M**): 9 pasos con las ecuaciones (KaTeX) y los números reales de la
  ventana actual: datos → PCA → normalización → compuertas LSTM → cabeza MLP/GELU → reconstrucción → geometría
  del corte (intersección arista-plano, fórmula del lazo, Dice, pesos MLS) → error (RMSE frente a baselines,
  reproduce `metrics.json`) → física (Catmull–Rom, volumen por divergencia, oscilador amortiguado).

> Solo investigación. El artefacto declara `research_only = true` y `clinical_validation = false`; el modelo es de
> un único sujeto (MRI1, pulmón izquierdo, fold 0). La textura del tejido, el brillo y la capa elástica son
> representación visual; las mallas, volúmenes, cortes y predicciones son datos y modelo reales.

## Arranque rápido

Requiere Docker con BuildKit (Docker Desktop o Engine ≥ 23). Desde la raíz del repositorio:

```bash
docker compose -f app/docker-compose.yml up --build
```

Abre **http://localhost:8000** en Chrome. El puerto queda ligado a `127.0.0.1` (no se expone a la red);
para otro puerto: `LMP_PORT=8080 docker compose -f app/docker-compose.yml up --build`.

La imagen se construye en tres etapas: (1) compila la UI con Vite, (2) exporta los recursos del visor desde el
artefacto y `data/processed/sequences.zarr` (solo `MRI1_EE_left` y `MRI1_EE_right`), (3) imagen final con
FastAPI + ONNX Runtime, usuario sin privilegios y sistema de archivos de solo lectura.
`app/Dockerfile.dockerignore` define exactamente qué entra en el contexto de construcción.

## Controles

| Acción | Cómo |
|---|---|
| Reproducir / pausar | `Espacio` o el botón ▶ |
| Paso a paso | `←` / `→` (cuadros de 0.44 s) |
| Horizonte de predicción | `1`–`4` (+0.44 … +1.78 s) |
| Proceso matemático | `M`; `←`/`→` sobre los pasos para navegar |
| Cortar el pulmón por el plano | `C` o botón *Cortar* |
| Vista frontal | `F` (más presets en la barra de cámara) |
| Mover el plano | deslizador o rueda del ratón sobre el corte 2D |
| Colocar el punto objetivo | clic sobre el corte 2D |
| Estirar el tejido | `Shift` + arrastrar sobre un pulmón (o activa *Tocar* y arrastra) |
| Golpecito al tejido | doble clic sobre un pulmón |
| Ampliar el corte | botón ⤢ en el panel *Corte* |

## Arquitectura

```
app/
├── Dockerfile, Dockerfile.dockerignore, docker-compose.yml
├── tools/export_assets.py        # artefacto + zarr → app/backend/assets (posiciones, caras, pesos LSTM, split)
├── backend/
│   ├── lung_viewer/service.py    # carga LungMotionPredictor (checksums verificados), replay ONNX por lotes,
│   │                             # métricas por ventana, volúmenes, traza paso a paso del modelo
│   ├── lung_viewer/lstm_trace.py # forward NumPy con compuertas/estados intermedios (paridad con ONNX < 1e-5)
│   ├── lung_viewer/api.py        # FastAPI: /api/meta, /api/blob/{name}, /api/trace/{frame}, POST /api/predict
│   └── tests/test_viewer.py      # paridad, replay = motor oficial, métricas = metrics.json, API
└── frontend/                     # Vite + TypeScript estricto, three, gsap, uplot, katex
    └── src/{core,geometry,physics,scene,ui}
```

API:

- `GET /api/health`, `GET /api/meta` (contrato, config, métricas, resumen del bloque de prueba).
- `GET /api/blob/{name}`: arrays float32/int32 crudos (gzip), p. ej. `left_positions` (1500×1053×3).
- `GET /api/trace/{frame}`: ejecuta el motor oficial sobre la ventana que termina en `frame` y devuelve todos los
  intermedios (coeficientes PCA, z, compuertas de ambas capas LSTM, activaciones, Δz, Δc, estadísticas).
- `POST /api/predict` con `{"frames": {"dtype":"f32","shape":[T,1053,3],"data":"<base64>"}}`.

## Desarrollo sin Docker

```bash
# 1. recursos del visor (una vez)
PYTHONPATH=src .venv/bin/python app/tools/export_assets.py \
  --artifact "artifacts/exports/lung-motion-prediction/v0.1.0+MRI1_EE_left.f0" \
  --zarr data/processed/sequences.zarr --out app/backend/assets

# 2. backend (entorno con app/backend/requirements.txt)
LMP_ARTIFACT_DIR="artifacts/exports/lung-motion-prediction/v0.1.0+MRI1_EE_left.f0" \
LMP_ASSETS_DIR=app/backend/assets PYTHONPATH="src:app/backend" uvicorn lung_viewer.api:app --port 8000

# 3. frontend con recarga en caliente (proxy /api → :8000)
cd app/frontend && npm install && npm run dev      # http://localhost:5173

# pruebas del backend
LMP_ARTIFACT_DIR=... LMP_ASSETS_DIR=app/backend/assets PYTHONPATH="src:app/backend" python -m pytest app/backend/tests
```

## Notas de interpretación

- Ejes del sistema de la RM: x lateral (pulmón izquierdo en +x), z cráneo-caudal (+ superior). El signo de y
  (anterior/posterior) no está verificado en el conjunto de datos, por eso los bordes del corte axial se llaman
  «y mín.» / «y máx.».
- La secuencia es la misma con la que se entrenó: la referencia honesta es el bloque **PRUEBA** (cuadros 0–299),
  marcado en la línea de tiempo; en ENTRENAMIENTO el error es optimista.
- En los bordes del contorno, |Δ| y error se miden a lo largo de su eje (un extremo puede deslizarse por un
  borde casi plano sin que el borde se mueva).
