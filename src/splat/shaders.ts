/** GLSL ES 3.00 sources for the three-pass surface splatting pipeline. */

export const SPLAT_VS = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;   // quad corner in [-1,1]^2
layout(location=1) in vec4 aPosRad;   // u16 chunk-relative position, u16 radius
layout(location=2) in vec3 aNormal;   // i8 normalised
layout(location=3) in vec3 aColor;    // u8 normalised sRGB
uniform mat4 uView;                   // world -> camera (OpenCV: +Z forward, +Y down)
uniform mat4 uProj;                   // camera -> clip
uniform vec4 uCam;                    // px per metre at z=1 (persp) or px per metre (ortho) | ortho 0/1 | min radius px | cull back faces 0/1
uniform vec4 uEps;                    // visibility offset: abs m | per metre of depth | per radius | 1 = visibility pass
uniform vec4 uFade;                   // near fade start m | near fade end m | clip above world y | 1 = keep sRGB (8-bit path)
uniform vec3 uOrigin;                 // chunk origin
uniform vec4 uScale;                  // chunk quantisation steps (xyz), radius step (w)
uniform vec3 uLod;                    // radius scale | prefix length | 1 / fade band
out vec2 vUv;
flat out vec4 vColor;                 // rgb, weight multiplier
flat out vec2 vFade;                  // near fade (1 = opaque), dither seed

vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);   // outside the clip volume = culled
  vUv = vec2(0.0); vColor = vec4(0.0); vFade = vec2(1.0, 0.0);
  vec3 pw = uOrigin + aPosRad.xyz * uScale.xyz;
  if (pw.y > uFade.z) return;
  float r = aPosRad.w * uScale.w * uLod.x;
  vec3 pc = (uView * vec4(pw, 1.0)).xyz;
  bool ortho = uCam.y > 0.5;
  float dist = length(pc);
  if (!ortho && pc.z < -r) return;
  vec3 v = ortho ? vec3(0.0, 0.0, -1.0) : -pc / max(dist, 1e-6);
  vec3 n = normalize(mat3(uView) * aNormal);
  float cosv = dot(n, v);
  if (cosv < 0.0) {
    if (uCam.w > 0.5) return;
    n = -n; cosv = -cosv;
  }
  // Never let a disc degenerate to a sliver: bend edge-on discs towards the viewer.
  const float CMIN = 0.2;
  if (cosv < CMIN) { n = normalize(n + v * (CMIN - cosv)); cosv = max(dot(n, v), 0.05); }
  vec3 t1 = cross(n, v);
  float l = length(t1);
  t1 = l > 1e-4 ? t1 / l : normalize(cross(n, abs(n.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
  vec3 t2 = cross(n, t1);
  // Screen-space lower bound: at least uCam.z pixels of radius along both projected axes.
  float pxm = ortho ? uCam.x : uCam.x / max(pc.z, 1e-3);
  float minr = uCam.z / pxm;
  float s1 = max(r, minr), s2 = max(r, minr / cosv);
  vec3 q = pc + t1 * (aCorner.x * s1) + t2 * (aCorner.y * s2);
  if (uEps.w > 0.5) {
    // Visibility pass: push the disc away from the eye along the view rays (same footprint, deeper).
    float e = max(uEps.x, uEps.z * r) + uEps.y * (ortho ? 0.0 : pc.z);
    if (ortho) q.z += e; else q *= 1.0 + e / max(length(q), 1e-4);
  }
  gl_Position = uProj * vec4(q, 1.0);
  vUv = aCorner;
  float lodFade = clamp((uLod.y - float(gl_InstanceID)) * uLod.z, 0.0, 1.0);
  vColor = vec4(uFade.w > 0.5 ? aColor : toLinear(aColor), lodFade);
  vFade = vec2(ortho ? 1.0 : smoothstep(uFade.x, uFade.y, dist), float(gl_InstanceID & 255) * 0.618);
}
`;

const FS_COMMON = /* glsl */ `#version 300 es
precision highp float;
in vec2 vUv;
flat in vec4 vColor;
flat in vec2 vFade;
out vec4 o;
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
`;

/** Pass 1: depth only. */
export const VIS_FS = FS_COMMON + /* glsl */ `
void main() {
  if (dot(vUv, vUv) > 1.0) discard;
  if (vFade.x < 1.0 && ign(gl_FragCoord.xy) >= vFade.x) discard;
  o = vec4(0.0);
}
`;

/** Pass 2: kernel-weighted colour + weight, additively blended. */
export const ACC_FS = FS_COMMON + /* glsl */ `
uniform vec4 uKernel;   // sharpness a | exp(-a) | weight scale | dither amplitude (8-bit path)
void main() {
  float d2 = dot(vUv, vUv);
  if (d2 > 1.0) discard;
  if (vFade.x < 1.0 && ign(gl_FragCoord.xy) >= vFade.x) discard;
  float w = (exp(-uKernel.x * d2) - uKernel.y) * vColor.a * uKernel.z;
  o = vec4(vColor.rgb * w, w);
  if (uKernel.w > 0.0) o += (ign(gl_FragCoord.xy + vFade.y * 17.0) - 0.5) * uKernel.w;
}
`;

export const QUAD_VS = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;
out vec2 vUv;
void main() { vUv = aCorner * 0.5 + 0.5; gl_Position = vec4(aCorner, 0.0, 1.0); }
`;

/** Pass 3: normalise, fill sub-pixel cracks, encode. */
export const RESOLVE_FS = /* glsl */ `#version 300 es
precision highp float;
uniform sampler2D uAcc;
uniform sampler2D uDepth;
uniform vec4 uRect;     // uv scale of the used sub-rectangle (xy), texel size (zw)
uniform vec4 uBg;       // background (sRGB), w: 1 = accumulated colours are already sRGB (8-bit path)
uniform vec4 uParams;   // weight threshold | crack depth ratio | unused | unused
in vec2 vUv;
out vec4 o;
vec3 toSrgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
vec2 lim;
vec4 acc(vec2 uv) { return texture(uAcc, min(uv, lim)); }
float dep(vec2 uv) { return texture(uDepth, min(uv, lim)).r; }
void main() {
  lim = uRect.xy - 0.5 * uRect.zw;
  vec2 uv = vUv * uRect.xy;
  vec2 t = uRect.zw;
  vec4 a = acc(uv);
  float thr = uParams.x;
  // Neighbourhood (8 around). Used to (1) fill pixels no splat covered, (2) replace pixels where a far
  // surface shows through a one-pixel crack of a near surface.
  vec2 offs[8] = vec2[8](vec2(-1.,0.), vec2(1.,0.), vec2(0.,-1.), vec2(0.,1.), vec2(-1.,-1.), vec2(1.,-1.), vec2(-1.,1.), vec2(1.,1.));
  float d0 = dep(uv);
  vec4 sum = vec4(0.0); float cnt = 0.0; vec4 nearSum = vec4(0.0); float nearCnt = 0.0;
  for (int i = 0; i < 8; i++) {
    vec2 q = uv + offs[i] * t;
    vec4 s = acc(q);
    if (s.a > thr) {
      sum += s / s.a; cnt += 1.0;
      if (dep(q) < d0 - uParams.y * (1.0 - d0)) { nearSum += s / s.a; nearCnt += 1.0; }
    }
  }
  vec3 c; float have = 1.0;
  if (a.a > thr) {
    c = a.rgb / a.a;
    if (nearCnt >= 6.0) c = nearSum.rgb / nearCnt;
  } else if (cnt >= 5.0) {
    c = sum.rgb / cnt;
  } else { c = vec3(0.0); have = 0.0; }
  vec3 srgb = uBg.w > 0.5 ? c : toSrgb(c);
  o = vec4(mix(uBg.rgb, srgb, have), 1.0);
}
`;

export const LINE_VS = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
uniform mat4 uView;
uniform mat4 uProj;
void main() { gl_Position = uProj * (uView * vec4(aPos, 1.0)); }
`;
export const LINE_FS = /* glsl */ `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 o;
void main() { o = uColor; }
`;
