/**
 * Privacy guarantee, enforced by the browser: the app may only talk to itself and download AI models from
 * Hugging Face. Any attempt (by our code or a dependency) to send data anywhere else is blocked.
 * Applied to the page via a <meta> tag and to the background workers via the service worker's response headers.
 */
export const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval' blob:",
  "worker-src 'self' blob:",
  // model downloads only (huggingface.co redirects to its *.hf.co CDN)
  "connect-src 'self' blob: data: https://huggingface.co https://*.huggingface.co https://*.hf.co",
  "img-src 'self' blob: data:",
  "media-src 'self' blob: mediastream:",
  "style-src 'self' 'unsafe-inline'",
  "font-src 'self'",
  "manifest-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'none'",
].join('; ');
