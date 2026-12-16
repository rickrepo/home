// Production-build smoke test config: bundles tests/ml/index.html (+ the ML worker and the ORT
// wasm assets) so we can check that the built app loads everything from its own origin.
//   npx vite build --config tests/ml/vite.build.config.ts --outDir <dir>
import { defineConfig, mergeConfig } from 'vite';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
// @ts-ignore -- vite's native config loader wants the explicit extension
import base from '../../vite.config.ts';

const here = dirname(fileURLToPath(import.meta.url));
export default mergeConfig(base as any, defineConfig({
  root: here,
  build: { rollupOptions: { input: resolve(here, 'index.html') }, emptyOutDir: true },
}));
