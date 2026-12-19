import { defineConfig } from "vite";

export default defineConfig({
  // Relative paths, so the built site works from any folder (GitHub Pages, a subpath, a file server).
  base: "./",
  worker: {
    format: "es",
  },
});
