import * as THREE from 'three';

const VERTEX = `
attribute vec4 aInfo;   // x: random order, y: 1 for a nodule, z: rank by score 0..1, w: kept by the judge
uniform float uSize, uPixels, uCount, uTurn, uSweep, uDrop, uBySweep;
varying vec4 vInfo;
varying float vShow;
varying float vFlash;
varying float vPixels;
varying vec4 vClip;
void main() {
  vInfo = aInfo;
  vec4 view = viewMatrix * vec4(position, 1.0);
  float reveal = uBySweep > 0.5 ? step(uSweep, position.y) : step(aInfo.x, uCount);
  float age = uBySweep > 0.5 ? (position.y - uSweep) * 9.0 : (uCount - aInfo.x) * 26.0;
  vFlash = reveal * exp(-max(age, 0.0));
  float gone = aInfo.w > 0.5 ? 0.0 : step(aInfo.z, uDrop * 1.02 - 0.001);
  float fading = aInfo.w > 0.5 ? 0.0 : smoothstep(0.05, 0.0, abs(aInfo.z - uDrop)) * step(0.001, uDrop);
  vShow = reveal * (1.0 - gone);
  vFlash += fading * (1.0 - gone) * 0.8;
  float grow = 1.0 + 0.9 * aInfo.w * uDrop + 1.4 * aInfo.y * uTurn;
  vPixels = max(uSize * grow * uPixels / -view.z, 3.0);
  gl_PointSize = vPixels;
  gl_Position = projectionMatrix * view;
  vClip = gl_Position;
}
`;

const FRAGMENT = `
uniform sampler2D uDepth;
uniform vec3 uCold, uWarm, uModel;
uniform float uTurn, uGlow, uBracket, uRing, uView;
varying vec4 vInfo;
varying float vShow;
varying float vFlash;
varying float vPixels;
varying vec4 vClip;
void main() {
  if (vShow <= 0.0 || uGlow <= 0.0) discard;
  vec4 wall = texture2D(uDepth, vClip.xy / vClip.w * 0.5 + 0.5);
  float hidden = smoothstep(0.0, 0.05, vClip.w - wall.r) * wall.g;
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = length(q);
  vec3 c;
  if (uBracket > 0.5) {
    vec2 a = abs(q);
    float line = 2.6 / vPixels;
    float box = step(max(a.x, a.y), 0.62) * step(0.62 - line * 1.6, max(a.x, a.y)) * step(0.24, min(a.x, a.y));
    float ring = vInfo.y * uRing * smoothstep(line * 1.6, line * 0.6, abs(r - 0.92));
    c = uModel * box * (0.9 + 2.5 * vFlash) + uWarm * ring * 1.3 + uModel * exp(-r * r * 26.0) * (0.25 + vFlash);
  } else {
    float warm = vInfo.y * uTurn;
    float core = exp(-r * r * mix(34.0, 60.0, warm)), halo = exp(-r * r * 5.0) * 0.09;
    c = mix(uCold, uWarm, warm) * (core * mix(1.5, 5.0, warm) + halo * mix(1.0, 3.0, warm)) * (1.0 + 3.0 * vFlash);
    c *= mix(1.0, 0.45, uTurn * (1.0 - vInfo.y));
  }
  gl_FragColor = vec4(c * uGlow * (1.0 - 0.94 * hidden) * smoothstep(1.0, 0.9, r * step(uBracket, 0.5)), 1.0);
}
`;

/**
 * Lights (or the model's corner brackets) at real positions inside the chest. They sit behind
 * vessels correctly because they read the depth of the ray-marched scan.
 */
export function createMarks({ points, size, bracket }) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points.flatMap((p) => p.at.toArray()), 3));
  geometry.setAttribute('aInfo', new THREE.Float32BufferAttribute(points.flatMap((p) => p.info), 4));
  const uniforms = {
    uSize: { value: size }, uPixels: { value: 1000 }, uCount: { value: 0 }, uTurn: { value: 0 }, uSweep: { value: 9 },
    uDrop: { value: 0 }, uBySweep: { value: bracket ? 1 : 0 }, uBracket: { value: bracket ? 1 : 0 }, uRing: { value: 0 },
    uGlow: { value: 1 }, uDepth: { value: null }, uView: { value: 1 },
    uCold: { value: [0.72, 0.86, 1.0] }, uWarm: { value: [1.0, 0.50, 0.09] }, uModel: { value: [0.16, 0.72, 1.0] },
  };
  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms, transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const mesh = new THREE.Points(geometry, material);
  mesh.frustumCulled = false;
  return { mesh, u: uniforms };
}
