import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const demo = process.env.VITE_DEMO === "1";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: demo ? "../site" : "../bioscience_engine/server/static",
    emptyOutDir: true,
  },
  server: {
    // Start the back end with `bio app --no-browser` and pass its token as BIO_TOKEN.
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8420",
        headers: { Authorization: `Bearer ${process.env.BIO_TOKEN ?? ""}` },
        configure: (proxy) => proxy.on("proxyReq", (req) => req.removeHeader("origin")),
        changeOrigin: true,
      },
    },
  },
});
