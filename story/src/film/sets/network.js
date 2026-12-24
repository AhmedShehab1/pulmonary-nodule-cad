import * as THREE from 'three';
import { clamp01 } from '../blend.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';

const GAP = 3.0; // distance between stages along the corridor
const FLOOR = 46; // activations below this (0..255) are not drawn

/** Rings of cubes for each stage: `[cubes, radius, cube size]`. */
const RINGS = [
  [[8, 1.95, 1.0]],
  [[8, 1.15, 0.52], [8, 1.95, 0.60]],
  [[12, 0.95, 0.30], [20, 1.65, 0.36]],
  [[14, 0.55, 0.15], [22, 0.95, 0.18], [28, 1.40, 0.21]],
];

const VERTEX = `
attribute vec4 aVoxel;   // xyz centre, w size
attribute vec2 aValue;   // brightness 0..1, stage
uniform float uWave, uGain;
varying vec3 vColor;
void main() {
  // Cubes shrink away in front of the lens instead of filling the picture.
  float room = smoothstep(0.7, 2.0, -(viewMatrix * vec4(aVoxel.xyz, 1.0)).z);
  vec3 world = aVoxel.xyz + position * aVoxel.w * room;
  float lit = smoothstep(uWave + 0.9, uWave - 0.1, aValue.y);
  float front = exp(-pow((aValue.y - uWave) * 1.6, 2.0));
  float v = aValue.x;
  vec3 cool = mix(vec3(0.015, 0.07, 0.12), vec3(0.16, 0.72, 1.0), smoothstep(0.1, 0.65, v));
  vec3 c = mix(cool, vec3(1.0, 0.98, 0.92) * 1.5, smoothstep(0.62, 1.0, v));
  float face = 0.55 + 0.45 * normal.y * 0.6 + 0.25 * abs(normal.x);
  vColor = c * v * face * (0.05 + lit * 0.95 + front * 1.6) * uGain;
  gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
}
`;

const FRAGMENT = 'varying vec3 vColor; void main() { gl_FragColor = vec4(vColor, 1.0); }';

const LINK_VERTEX = `
attribute float aStage;
uniform float uWave;
varying float vGlow;
void main() {
  vGlow = 0.10 + 1.5 * exp(-pow((aStage - uWave) * 2.4, 2.0));
  gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0);
}
`;
const LINK_FRAGMENT = 'uniform float uLinks; varying float vGlow; void main() { gl_FragColor = vec4(vec3(0.10, 0.42, 0.62) * vGlow * uLinks, 1.0); }';

function readBytes(image) {
  const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const { data } = context.getImageData(0, 0, image.width, image.height);
  return Uint8Array.from({ length: data.length / 4 }, (_, i) => data[i * 4]);
}

/** Cube centres of one stage, spread over its rings. */
function stageCubes(stage) {
  return RINGS[stage].flatMap(([count, radius, size], ring) =>
    Array.from({ length: count }, (_, i) => {
      const angle = ((i + 0.5 * (ring % 2)) / count) * Math.PI * 2 + stage * 0.35 + 0.39;
      return { center: [Math.cos(angle) * radius, Math.sin(angle) * radius, -(stage + 1) * GAP], size };
    }),
  );
}

/** Adds the voxels of one activation volume `[depth, rows, cols]` as small cubes. */
function addVolume(out, { bytes, start, shape: [depth, rows, cols], center, size, stage }) {
  const step = size / Math.max(rows, cols);
  for (let i = 0; i < depth * rows * cols; i++) {
    const v = bytes[start + i];
    if (v >= FLOOR) {
      const [k, r, c] = [Math.floor(i / (rows * cols)), Math.floor(i / cols) % rows, i % cols];
      out.voxels.push(
        center[0] + (c - (cols - 1) / 2) * step, center[1] + (k - (depth - 1) / 2) * step, center[2] + ((rows - 1) / 2 - r) * step, step * 0.82,
      );
      out.values.push((v - FLOOR) / (255 - FLOOR), stage);
    }
  }
}

function collectStages(bytes, shapes) {
  const out = { voxels: [], values: [] };
  const centers = [];
  let start = 0;
  shapes.forEach(([channels, ...shape], stage) => {
    const cubes = stageCubes(stage);
    centers.push(cubes.map((cube) => cube.center));
    for (let i = 0; i < channels; i++) {
      addVolume(out, { bytes, start, shape, center: cubes[i].center, size: cubes[i].size, stage: stage + 1 });
      start += shape[0] * shape[1] * shape[2];
    }
  });
  return { ...out, centers };
}

/** The input box itself, from the same crop atlas the light box uses. */
function addInput(out, image) {
  const pixels = readBytes(image);
  const bytes = new Uint8Array(32 * 48 * 48);
  for (let k = 0; k < 32; k++) {
    for (let r = 0; r < 48; r++) {
      const row = (Math.floor(k / 8) * 48 + r) * image.width + (k % 8) * 48;
      bytes.set(pixels.subarray(row, row + 48), (k * 48 + r) * 48);
    }
  }
  const lifted = bytes.map((v) => (v > 66 ? Math.min(255, v * 1.15) : 0));
  addVolume(out, { bytes: lifted, start: 0, shape: [32, 48, 48], center: [0, 0, 0], size: 1.5, stage: 0 });
}

function createVoxels({ voxels, values }, uniforms) {
  const geometry = new THREE.InstancedBufferGeometry();
  const cube = new THREE.BoxGeometry(1, 1, 1);
  geometry.index = cube.index;
  geometry.setAttribute('position', cube.getAttribute('position'));
  geometry.setAttribute('normal', cube.getAttribute('normal'));
  geometry.setAttribute('aVoxel', new THREE.InstancedBufferAttribute(new Float32Array(voxels), 4));
  geometry.setAttribute('aValue', new THREE.InstancedBufferAttribute(new Float32Array(values), 2));
  geometry.instanceCount = voxels.length / 4;
  const mesh = new THREE.Mesh(geometry, new THREE.ShaderMaterial({ vertexShader: VERTEX, fragmentShader: FRAGMENT, uniforms }));
  mesh.frustumCulled = false;
  return mesh;
}

/** Thin lines from every cube to three cubes of the next stage. */
function createLinks(centers, uniforms) {
  const points = [];
  const stages = [];
  const rows = [[[0, 0, 0]], ...centers, [[0, 0, -(centers.length + 1) * GAP]]];
  rows.slice(0, -1).forEach((from, stage) => {
    const to = rows[stage + 1];
    const fan = stage === 0 ? to.length : 3;
    from.forEach((a, i) => {
      for (let n = 0; n < Math.min(fan, to.length); n++) {
        const b = to[(i * 5 + n * 7 + n) % to.length];
        points.push(...a, ...b);
        stages.push(stage, stage + 1);
      }
    });
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  geometry.setAttribute('aStage', new THREE.Float32BufferAttribute(stages, 1));
  const material = new THREE.ShaderMaterial({ vertexShader: LINK_VERTEX, fragmentShader: LINK_FRAGMENT, uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const mesh = new THREE.LineSegments(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
}

const LAMP_FRAGMENT = `
uniform float uVerdict;
varying vec2 vUv;
void main() {
  float r = length(vUv - 0.5) * 2.0;
  float core = exp(-r * r * 60.0) * 9.0 + exp(-r * r * 9.0) * 0.55 + exp(-r * 5.0) * 0.12;
  gl_FragColor = vec4(vec3(1.0, 0.50, 0.10) * core * uVerdict, 1.0);
}
`;

function createLamp(uniforms) {
  const material = new THREE.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: LAMP_FRAGMENT, uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(3.2, 3.2), material);
  mesh.position.z = -5 * GAP;
  return mesh;
}

/** A corridor of what the judge really computes on our nodule, stage by stage. */
export function createNetwork(gpu, { images, json }) {
  const room = createRoom(gpu);
  const scene = new THREE.Scene();
  const uniforms = { uWave: { value: 0 }, uGain: { value: 1 }, uLinks: { value: 0 }, uVerdict: { value: 0 } };
  const stages = collectStages(readBytes(images.classifierVolumes), json.activations.classifier.block_shapes);
  addInput(stages, images.crop);
  scene.add(createVoxels(stages, uniforms), createLinks(stages.centers, uniforms), createLamp(uniforms));
  return {
    defaults: { ...CAMERA_DEFAULTS, wave: 0, gain: 1.5, links: 0.5, verdict: 0, dist: 4 },
    resize: room.resize,
    project: room.view.project,
    lamp: new THREE.Vector3(0, 0, -5 * GAP),
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      uniforms.uWave.value = p.wave;
      uniforms.uGain.value = p.gain;
      uniforms.uLinks.value = p.links;
      uniforms.uVerdict.value = clamp01(p.verdict);
      return room.render(renderer, scene, p, time.slot);
    },
  };
}
