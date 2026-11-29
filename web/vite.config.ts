import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// BASE_PATH is "/llm-benchmark-explorer/" for GitHub Pages and "/" locally.
export default defineConfig({
  base: process.env.BASE_PATH ?? "/",
  plugins: [react()],
  // Plotly's source modules (used for the partial bundle) reference Node's `global`.
  define: { global: "globalThis" },
  worker: { format: "es" },
  build: { target: "es2023", sourcemap: true, chunkSizeWarningLimit: 2000 },
  server: { host: "127.0.0.1", port: 25173, strictPort: true },
  preview: { host: "127.0.0.1", port: 25174 },
  test: { environment: "node", include: ["test/**/*.test.ts"] },
});
