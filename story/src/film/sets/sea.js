import * as THREE from 'three';
import { createTarget } from '../gl.js';
import { NOISE, SKY, skyUniforms } from '../glsl.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';

const WIDTH = 7.5; // the patient's 360 mm, seen from the feet
const TALL = 2.3;
const DEG = Math.PI / 180;

const log10Odds = (score) => Math.log10(Math.min(1 - 1e-6, Math.max(1e-6, score)) / (1 - Math.min(1 - 1e-6, Math.max(1e-6, score))));

const COLUMN_VERTEX = `
attribute vec4 aSpot;   // x, z, top, nodule
uniform float uLevel, uRise, uMirror, uThick;
varying vec3 vWorld, vFace;
varying float vNodule, vTop, vSkip;
void main() {
  float top = mix(-0.4, aSpot.z, uRise);
  float wide = uThick * (1.0 + 0.6 * aSpot.w);
  vec3 p = vec3(aSpot.x + position.x * wide, mix(-1.6, top, position.y + 0.5), aSpot.y + position.z * wide);
  vWorld = p;
  vFace = normal;
  vNodule = aSpot.w;
  vTop = top;
  vSkip = uMirror > 0.5 ? uLevel - p.y : -1.0;
  if (uMirror > 0.5) p.y = 2.0 * uLevel - p.y;
  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
}
`;

const COLUMN_FRAGMENT = `
uniform float uLevel, uCaps;
uniform vec3 uEye;
varying vec3 vWorld, vFace;
varying float vNodule, vTop, vSkip;
${NOISE}
${SKY}
void main() {
  if (vSkip > 0.0) discard;
  vec3 n = normalize(vFace);
  float wet = smoothstep(0.16, 0.02, vWorld.y - uLevel);
  vec3 stone = mix(vec3(0.74, 0.72, 0.69), vec3(0.95, 0.60, 0.22), vNodule * uCaps * 0.55);
  stone *= 0.92 + 0.08 * value2(vWorld.xy * 60.0 + vWorld.z * 40.0);
  stone *= mix(1.0, 0.42, wet);
  vec3 c = stone * (uSunColor * max(dot(n, uSun), 0.0) * 0.55 + mix(uSkyLow * 0.42, uSkyHigh * 1.6 + 0.10, n.y * 0.5 + 0.5));
  float cap = smoothstep(0.035, 0.0, vTop - vWorld.y);
  c += vec3(1.0, 0.46, 0.07) * cap * vNodule * uCaps * 5.0;
  vec3 ray = vWorld - uEye;
  c = mix(c, skyBase(normalize(vec3(ray.x, 0.03, ray.z))), 1.0 - exp(-max(length(ray) - 3.0, 0.0) * 0.045));
  gl_FragColor = vec4(c, 1.0);
}
`;

const WATER_VERTEX = `
uniform float uLevel;
varying vec3 vWorld;
void main() {
  vWorld = vec3(position.x, uLevel, position.z);
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const WATER_FRAGMENT = `
uniform sampler2D uReflection;
uniform vec2 uSize;
uniform vec3 uEye;
uniform float uTime;
varying vec3 vWorld;
${NOISE}
${SKY}
vec2 slope(vec2 p, float far) {
  vec2 s = vec2(0.0);
  float a = 0.050, f = 1.1;
  vec2 d = normalize(vec2(0.8, 0.6));
  p += 0.35 * vec2(value2(p * 0.4 + uTime * 0.05), value2(p * 0.4 + 9.0 - uTime * 0.04));
  for (int i = 0; i < 9; i++) {
    float calm = exp(-far * f * 0.010);
    float w = dot(d, p) * f + uTime * sqrt(f) * 0.9;
    s += d * cos(w) * a * f * calm * exp(sin(w) - 1.0) * 1.5;
    p += d * cos(w) * a * 0.35;
    a *= 0.74;
    f *= 1.62;
    d = mat2(0.42, 0.91, -0.91, 0.42) * d;
  }
  return s;
}
void main() {
  vec3 ray = vWorld - uEye;
  float far = length(ray);
  vec3 rd = ray / far;
  vec2 s = slope(vWorld.xz, far);
  vec3 n = normalize(vec3(-s.x, 1.0, -s.y));
  float facing = max(dot(-rd, n), 0.0);
  float fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
  vec3 r = reflect(rd, n);
  r.y = abs(r.y) + 0.002;
  vec2 uv = gl_FragCoord.xy / uSize + vec2(-s.x, -abs(s.y)) * vec2(0.10, 0.22) / (1.0 + far * 0.12);
  vec4 seen = texture2D(uReflection, uv);
  vec3 above = mix(sky(r), seen.rgb, seen.a);
  vec3 deep = vec3(0.006, 0.045, 0.055) + vec3(0.02, 0.10, 0.10) * pow(max(dot(rd, uSun), 0.0), 3.0) * 0.5;
  deep += vec3(0.02, 0.11, 0.10) * smoothstep(0.02, 0.16, length(s)) * 0.6;
  vec3 c = mix(deep, above, fresnel);
  c = mix(c, skyBase(normalize(vec3(ray.x, 0.02, ray.z))), 1.0 - exp(-max(far - 5.0, 0.0) * 0.030));
  gl_FragColor = vec4(c, 1.0);
}
`;

const DOME_VERTEX = 'varying vec3 vRay; uniform vec3 uEye; void main() { vRay = position; vec4 p = projectionMatrix * viewMatrix * vec4(position * 40.0 + uEye, 1.0); gl_Position = p; }';
const DOME_FRAGMENT = `varying vec3 vRay;\n${NOISE}\n${SKY}\nvoid main() { gl_FragColor = vec4(sky(normalize(vRay)), 1.0); }`;

/** Pushes two columns apart if they are closer than `gap`. */
function separate(a, b, gap) {
  const [dx, dz] = [b.x - a.x, b.z - a.z];
  const d = Math.hypot(dx, dz) || 1e-3;
  if (d >= gap) {
    return;
  }
  const push = ((gap - d) / d) * 0.5;
  a.x -= dx * push;
  a.z -= dz * push;
  b.x += dx * push;
  b.z += dz * push;
}

/** Moves columns apart until none overlap, keeping the layout of the chest. */
function spread(spots, gap) {
  for (let round = 0; round < 60; round++) {
    spots.forEach((a, i) => spots.slice(i + 1).forEach((b) => separate(a, b, gap)));
  }
  return spots;
}

/** Column height of a score. Log odds, because most scores are far below one percent. */
function createScale(scores) {
  const odds = scores.map(log10Odds);
  const [low, high] = [Math.min(...odds), Math.max(...odds)];
  return (score) => ((log10Odds(score) - low) / (high - low)) * TALL;
}

/** Every suspect of our patient as a column. The judge's score is its height, the water is the threshold. */
export function createSea(gpu, { json }) {
  const { scan, evalTest } = json;
  const rows = evalTest.protagonist.candidates;
  const [, imageRows, imageCols] = scan.shape_irc;
  const [ox, oy] = scan.origin_xyz_mm;
  const [sx, sy] = scan.spacing_xyz_mm;
  const heightOf = createScale(rows.map((row) => row[4]));
  const spots = spread(rows.map(([x, y, , positive, score]) => ({
    x: ((x - ox) / sx / imageCols - 0.5) * WIDTH, z: ((y - oy) / sy / imageRows - 0.52) * WIDTH, top: heightOf(score), positive, score,
  })), 0.135);

  const room = createRoom(gpu);
  const reflection = createTarget({ depth: true });
  const scene = new THREE.Scene();
  const sky = skyUniforms();
  const shared = { uLevel: { value: 0 }, uRise: { value: 1 }, uCaps: { value: 0 }, uThick: { value: 0.062 }, uEye: { value: new THREE.Vector3() }, uTime: { value: 0 }, ...sky };
  const mirror = { value: 0 };

  const geometry = new THREE.InstancedBufferGeometry();
  const cube = new THREE.BoxGeometry(1, 1, 1);
  geometry.index = cube.index;
  geometry.setAttribute('position', cube.getAttribute('position'));
  geometry.setAttribute('normal', cube.getAttribute('normal'));
  geometry.setAttribute('aSpot', new THREE.InstancedBufferAttribute(new Float32Array(spots.flatMap((s) => [s.x, s.z, s.top, s.positive])), 4));
  geometry.instanceCount = spots.length;
  const columns = new THREE.Mesh(geometry, new THREE.ShaderMaterial({ vertexShader: COLUMN_VERTEX, fragmentShader: COLUMN_FRAGMENT, uniforms: { ...shared, uMirror: mirror }, side: THREE.DoubleSide }));
  const water = new THREE.Mesh(
    new THREE.PlaneGeometry(160, 160).rotateX(-Math.PI / 2),
    new THREE.ShaderMaterial({ vertexShader: WATER_VERTEX, fragmentShader: WATER_FRAGMENT, uniforms: { ...shared, uReflection: { value: reflection.texture }, uSize: { value: [1, 1] } }, side: THREE.DoubleSide }),
  );
  const dome = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), new THREE.ShaderMaterial({ vertexShader: DOME_VERTEX, fragmentShader: DOME_FRAGMENT, uniforms: shared, side: THREE.BackSide }));
  [columns, water, dome].forEach((mesh) => { mesh.frustumCulled = false; scene.add(mesh); });

  function reflect(renderer) {
    [water, dome].forEach((mesh) => { mesh.visible = false; });
    mirror.value = 1;
    renderer.setRenderTarget(reflection);
    renderer.setClearColor(0x000000, 0);
    renderer.clear();
    renderer.render(scene, room.view.camera);
    mirror.value = 0;
    [water, dome].forEach((mesh) => { mesh.visible = true; });
  }

  return {
    defaults: { ...CAMERA_DEFAULTS, level: 0, rise: 1, caps: 0, sunHeight: 7, sunTurn: 20, dist: 8, pitch: 0.16, ty: 0.7 },
    resize(width, height) {
      room.resize(width, height);
      reflection.setSize(Math.round(width / 2), Math.round(height / 2));
      water.material.uniforms.uSize.value = [width, height];
    },
    project: room.view.project,
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      const [turn, tall] = [p.sunTurn * DEG, p.sunHeight * DEG];
      sky.uSun.value = [Math.sin(turn) * Math.cos(tall), Math.sin(tall), -Math.cos(turn) * Math.cos(tall)];
      sky.uSkyTime.value = time.scene;
      shared.uTime.value = time.reduced ? 4 : time.scene;
      shared.uEye.value.copy(room.view.eye);
      shared.uLevel.value = p.level;
      shared.uRise.value = p.rise;
      shared.uCaps.value = p.caps;
      reflect(renderer);
      return room.render(renderer, scene, p, time.slot);
    },
  };
}

/** Column height of a score, and how many columns stand above a given height. */
export function seaScale({ evalTest }) {
  const rows = evalTest.protagonist.candidates;
  const heightOf = createScale(rows.map((row) => row[4]));
  const tops = rows.map((row) => ({ top: heightOf(row[4]), positive: row[3] }));
  return {
    heightOf,
    above: (level) => ({
      nodules: tops.filter((c) => c.positive && c.top > level).length,
      others: tops.filter((c) => !c.positive && c.top > level).length,
    }),
  };
}
