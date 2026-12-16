import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';
import fs from 'node:fs';
import path from 'node:path';
import { CSP } from './csp.config';

/** Production only: inject the Content-Security-Policy into index.html and the service worker. */
function privacyLock() {
  let outDir = 'dist';
  return {
    name: 'privacy-lock',
    apply: 'build' as const,
    configResolved(c: { build: { outDir: string }; root: string }) { outDir = path.resolve(c.root, c.build.outDir); },
    transformIndexHtml: (html: string) =>
      html.replace('<head>', `<head>\n    <meta http-equiv="Content-Security-Policy" content="${CSP}" />`),
    writeBundle() {
      const sw = path.join(outDir, 'sw.js');
      const src = fs.readFileSync(sw, 'utf8');
      if (!src.includes("'__CSP__'")) throw new Error('sw.js is missing the __CSP__ placeholder');
      fs.writeFileSync(sw, src.replace("'__CSP__'", JSON.stringify(CSP)));
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [preact(), privacyLock()],
  // Cross-origin isolation lets the WASM fallback use threads (~2x faster on phones without WebGPU).
  server: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  preview: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 4000 },
  optimizeDeps: { exclude: ['@huggingface/transformers'] },
  test: { include: ['src/**/*.test.ts'], environment: 'node' },
} as any);
