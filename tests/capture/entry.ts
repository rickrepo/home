// Test harness page for tests/capture/run.mjs (headless Chromium + fake camera). Exposes the module on window.
import * as capture from '../../src/capture';

(window as any).capture = capture;
(window as any).ready = true;
