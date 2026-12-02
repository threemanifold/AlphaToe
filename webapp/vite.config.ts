import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const page = (p: string) => fileURLToPath(new URL(p, import.meta.url));

export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    rollupOptions: { input: { main: page("./index.html"), architecture: page("./architecture.html") } },
  },
  test: { environment: "node" },
});
