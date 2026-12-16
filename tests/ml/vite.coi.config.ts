// Same as the app config, but serves with COOP/COEP so the page is cross-origin isolated
// (enables multi-threaded WASM). Used by `node tests/ml/run.mjs --coi`.
import { defineConfig, mergeConfig } from 'vite';
import base from '../../vite.config';

const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};
export default mergeConfig(base as any, defineConfig({ server: { headers }, preview: { headers } }));
