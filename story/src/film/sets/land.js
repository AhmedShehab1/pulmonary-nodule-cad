import * as THREE from 'three';
import { NOISE, SKY } from '../glsl.js';

const HEIGHT_PER_HU = 0.00024; // world units; 1000 HU stand 24 mm tall on a 360 mm wide slice

const VERTEX = `
uniform sampler2D uLand;
uniform float uRise, uClip, uBase, uScale;
varying vec2 vMap;
varying vec3 vWorld;
float ground(vec2 uv) {
  float hu = texture2D(uLand, uv).r;
  return clamp(hu, mix(-3024.0, -1000.0, uClip), mix(3071.0, 1000.0, uClip));
}
void main() {
  vMap = vec2(uv.x, 1.0 - uv.y);
  vec3 p = vec3(position.x, uBase + (ground(vMap) + 1000.0) * uScale * uRise, position.y);
  vWorld = p;
  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
}
`;

const FRAGMENT = `
uniform sampler2D uLand;
uniform float uRise, uClip, uBase, uScale, uWidth, uDay, uShow, uFilm, uLevels;
uniform vec3 uEye;
varying vec2 vMap;
varying vec3 vWorld;
${NOISE}
${SKY}
float ground(vec2 uv) {
  float hu = texture2D(uLand, uv).r;
  return clamp(hu, mix(-3024.0, -1000.0, uClip), mix(3071.0, 1000.0, uClip));
}
float height(vec2 uv) { return (ground(uv) + 1000.0) * uScale * uRise; }
void main() {
  float px = 1.0 / 512.0, unit = uWidth * px;
  float hx = height(vMap + vec2(px, 0)) - height(vMap - vec2(px, 0));
  float hz = height(vMap + vec2(0, px)) - height(vMap - vec2(0, px));
  vec3 n = normalize(vec3(-hx, 2.0 * unit, hz)); // rows run against z
  float here = vWorld.y - uBase;
  // Sun shadow: walk across the map towards the sun.
  vec2 step2 = normalize(vec2(uSun.x, -uSun.z)) * px * 1.6;
  float climb = uSun.y / length(uSun.xz) * uWidth * length(step2);
  float open = 1.0;
  float jitter = hash1(gl_FragCoord.xy);
  for (int i = 1; i < 56; i++) {
    float k = (float(i) + jitter) * (1.0 + float(i) * 0.035);
    vec2 q = vMap + step2 * k;
    if (q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) break;
    open = min(open, 1.0 - clamp((height(q) - here - climb * k) / (0.004 + climb * k * 0.10), 0.0, 1.0));
  }
  // Contact shade: how much higher the surroundings are.
  float shade = 0.0;
  for (int i = 0; i < 14; i++) {
    float a = float(i) * 2.39996 + jitter * 6.28, r = (2.0 + float(i) * 1.7) * px;
    float up = (height(vMap + vec2(cos(a), sin(a)) * r) - here) / (r * uWidth);
    shade += clamp(up, 0.0, 1.6);
  }
  float ao = exp(-shade * 0.17);
  float hu = ground(vMap);
  vec3 stone = mix(vec3(0.50, 0.55, 0.62), vec3(0.80, 0.74, 0.66), smoothstep(-900.0, 150.0, hu));
  stone = mix(stone, vec3(0.96, 0.93, 0.88), smoothstep(180.0, 700.0, hu));
  float band = hu / 100.0, line = abs(fract(band - 0.5) - 0.5) / max(fwidth(band), 1e-4);
  stone *= 1.0 - 0.22 * (1.0 - smoothstep(0.6, 1.6, line)) * smoothstep(1.2, 0.2, fwidth(band)) * uLevels;
  vec3 light = uSunColor * max(dot(n, uSun), 0.0) * open * 1.15;
  light += mix(vec3(0.16, 0.12, 0.10), uSkyHigh * 1.5 + 0.06, n.y * 0.5 + 0.5) * ao;
  light += uSkyLow * 0.22 * max(dot(n, normalize(vec3(uSun.x, 0.0, uSun.z))), 0.0) * ao;
  vec3 c = stone * light * 0.55;
  vec3 ray = vWorld - uEye;
  float d = length(ray);
  float mist = 1.0 - exp(-max(d - 1.2, 0.0) * 0.075 - max(-here - 0.10, 0.0) * 0.9);
  c = mix(c, skyBase(normalize(vec3(ray.x, abs(ray.y) * 0.15 + 0.02, ray.z))) * 0.92, clamp(mist, 0.0, 1.0));
  float seen = clamp((texture2D(uLand, vMap).r + 1000.0) / 1400.0, 0.0, 1.0);
  vec3 film = vec3(0.86, 0.95, 1.05) * seen * seen * 1.3;
  gl_FragColor = vec4(mix(film * uFilm, c, uDay), uShow);
}
`;

/** One real slice as a landscape: the height of every point is its measured density. */
export function createLand({ map, width, base, sky }) {
  const uniforms = {
    uLand: { value: map }, uRise: { value: 0 }, uClip: { value: 0 }, uBase: { value: base }, uWidth: { value: width },
    uScale: { value: HEIGHT_PER_HU }, uDay: { value: 0 }, uShow: { value: 1 }, uFilm: { value: 1 }, uLevels: { value: 1 },
    uEye: { value: new THREE.Vector3() }, ...sky,
  };
  const material = new THREE.ShaderMaterial({ vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, width, 640, 640), material);
  mesh.frustumCulled = false;

  function update(p, eye) {
    mesh.visible = p.land > 0.003;
    uniforms.uRise.value = p.rise;
    uniforms.uClip.value = p.clip;
    uniforms.uDay.value = p.day;
    uniforms.uFilm.value = p.land * 0.5;
    uniforms.uLevels.value = p.rise;
    uniforms.uEye.value.copy(eye);
  }
  return { mesh, update };
}
