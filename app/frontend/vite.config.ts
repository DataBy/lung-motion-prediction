import { defineConfig } from "vite";

// Dev: `npm run dev` proxies /api to the backend (uvicorn on :8000). Prod: built into ../backend/static.
export default defineConfig({
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { target: "es2022", outDir: "dist", chunkSizeWarningLimit: 2000, sourcemap: false },
});
