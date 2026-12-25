import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` also starts the panel's server (and that starts the engine). If one already runs, this does nothing.
const startServer = {
  name: "start-alphalab-server",
  apply: "serve",
  configureServer() {
    const root = fileURLToPath(new URL("..", import.meta.url));
    spawn(`${root}.venv/Scripts/pythonw.exe`, ["-m", "alphalab.web", "--no-browser"], { cwd: root, detached: true, stdio: "ignore" })
      .on("error", (e) => console.error("Could not start the AlphaLab server:", e.message))
      .unref();
  },
};

export default defineConfig({
  plugins: [react(), startServer],
  build: { chunkSizeWarningLimit: 1200 },
  // only for `npm run dev`: the page is served by Vite, the data by the Python server
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": { target: "http://127.0.0.1:8600", changeOrigin: true } } },
});
