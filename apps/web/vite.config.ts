import react from "@vitejs/plugin-react";
import os from "node:os";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const webRoot = fileURLToPath(new URL(".", import.meta.url));
const monorepoRoot = resolve(webRoot, "../..");
const apiTarget = process.env.FASTFIB_DEV_API_TARGET ?? "http://127.0.0.1:8000";

/**
 * Neuroglancer starts its workers with webpack's `new Worker(new URL(...))`; Vite needs `?worker` imports.
 * Each rewrite must match the installed Neuroglancer, or the build fails rather than ship broken workers.
 */
function neuroglancerWorkerPlugin(): Plugin {
  const normalizeId = (id: string) => id.split("?")[0].replaceAll("\\", "/");
  const rewrites = [
    {
      file: "/node_modules/neuroglancer/lib/data_management_context.js",
      importLine: 'import NeuroglancerChunkWorker from "./chunk_worker.bundle.js?worker";\n',
      pattern:
        /this\.worker = new Worker\(\s*\/\* webpackChunkName: "neuroglancer_chunk_worker" \*\/\s*new URL\("\.\/chunk_worker\.bundle\.js", import\.meta\.url\),\s*\{ type: "module" \}\s*\);/,
      replacement: "this.worker = new NeuroglancerChunkWorker();",
    },
    {
      file: "/node_modules/neuroglancer/lib/async_computation/request.js",
      importLine: 'import NeuroglancerAsyncComputationWorker from "../async_computation.bundle.js?worker";\n',
      pattern:
        /const worker = new Worker\(\s*\/\* webpackChunkName: "neuroglancer_async_computation" \*\/\s*new URL\("\.\.\/async_computation\.bundle\.js", import\.meta\.url\),\s*\{ type: "module" \}\s*\);/,
      replacement: "const worker = new NeuroglancerAsyncComputationWorker();",
    },
  ];

  return {
    name: "fastfib-neuroglancer-workers",
    enforce: "pre",
    transform(code, id) {
      const normalized = normalizeId(id);
      const rewrite = rewrites.find((item) => normalized.endsWith(item.file));
      if (!rewrite) return null;
      if (!rewrite.pattern.test(code)) {
        this.error(
          `Neuroglancer worker rewrite found no worker start in ${rewrite.file}; ` +
            "update neuroglancerWorkerPlugin in vite.config.ts for this Neuroglancer version.",
        );
      }
      return { code: rewrite.importLine + code.replace(rewrite.pattern, rewrite.replacement), map: null };
    },
  };
}

export default defineConfig({
  plugins: [
    react(),
    neuroglancerWorkerPlugin(),
    {
      name: "fastfib-dev-template-vars",
      apply: "serve",
      transformIndexHtml(html) {
        const hostname = process.env.SERVER_HOSTNAME ?? os.hostname();
        return html.replaceAll("__FASTFIB_SERVER_HOSTNAME__", hostname);
      },
    },
  ],
  optimizeDeps: {
    exclude: ["neuroglancer"],
    include: [
      "codemirror",
      "codemirror/addon/fold/brace-fold.js",
      "codemirror/addon/fold/foldcode.js",
      "codemirror/addon/fold/foldgutter.js",
      "codemirror/addon/lint/lint.js",
      "codemirror/mode/javascript/javascript.js",
      "core-js/actual/symbol/async-dispose.js",
      "core-js/actual/symbol/dispose.js",
      "crc-32",
      "crc-32/crc32c.js",
      "msgpackr",
      "nifti-reader-js",
      "numcodecs/blosc",
      "numcodecs/zstd",
    ],
  },
  server: {
    // This computer only, unless the developer chose the network (see scripts/dev.mjs). `--host` on
    // the command line overrides either.
    host: process.env.FASTFIB_DEV_ACCESS === "network" ? true : "127.0.0.1",
    port: 5173,
    strictPort: true,
    fs: {
      allow: [monorepoRoot],
    },
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: true,
      },
    },
  },
});
