import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, /api is proxied to the FastAPI backend so the browser sees one origin.
// In production set VITE_API_URL to the backend's public URL instead.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // 127.0.0.1, not localhost: Node may resolve localhost to IPv6 ::1 while
      // uvicorn listens on IPv4 only, which fails with ECONNREFUSED.
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
});
