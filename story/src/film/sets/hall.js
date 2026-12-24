import * as THREE from 'three';
import { clamp01, glide } from '../blend.js';
import { imageTexture } from '../gl.js';
import { createLightboxes, randomOrder } from '../lightboxes.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';

const STEP = 0.5;
const BOX = 0.45;
const HALF = 2.9; // half the width of the hall
const FLOOR = 0.42;
const SIDE_COLUMNS = 30;
const TRAIN_ROWS = 8;
const END_Z = -21.5;
const TEST_COLUMNS = 11;
const GROUPS = { train: 0, val: 1, test: 2, unused: 3 };

/** Where box number `n` of a group hangs: side walls for training, end wall for the test. */
const PLACES = {
  train(n) {
    const side = n % 2 ? 1 : -1;
    const m = Math.floor(n / 2);
    return { x: side * HALF, y: FLOOR + (TRAIN_ROWS - 1 - (m % TRAIN_ROWS)) * STEP, z: -Math.floor(m / TRAIN_ROWS) * STEP, turn: -side * Math.PI / 2 };
  },
  unused(n) {
    const side = n % 2 ? 1 : -1;
    const m = Math.floor(n / 2);
    return { x: side * HALF, y: FLOOR + (TRAIN_ROWS + Math.floor(m / SIDE_COLUMNS)) * STEP, z: -(m % SIDE_COLUMNS) * STEP, turn: -side * Math.PI / 2 };
  },
  val(n) {
    const side = n % 2 ? 1 : -1;
    const m = Math.floor(n / 2);
    return { x: side * HALF, y: FLOOR + 0.5 + (2 - (m % 3)) * STEP * 1.2, z: -SIDE_COLUMNS * STEP - 0.9 - Math.floor(m / 3) * STEP * 1.05, turn: -side * Math.PI / 2 };
  },
  test(n) {
    return { x: ((n % TEST_COLUMNS) - (TEST_COLUMNS - 1) / 2) * STEP, y: FLOOR + (7 - Math.floor(n / TEST_COLUMNS)) * STEP, z: END_Z, turn: 0 };
  },
};

const GATE_VERTEX = 'varying vec3 vWorld; varying vec3 vNormal2; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vWorld = w.xyz; vNormal2 = normalize(mat3(modelMatrix) * normal); gl_Position = projectionMatrix * viewMatrix * w; }';
const GATE_FRAGMENT = `
uniform float uTrain, uVal, uClosed, uSeal, uMirror;
varying vec3 vWorld;
varying vec3 vNormal2;
void main() {
  float y = abs(vWorld.y);
  // Light that falls on the steel from the rows of lit films along the walls.
  float near = exp(-abs(abs(vWorld.x) - 2.9) * 0.9);
  vec3 c = vec3(0.030, 0.034, 0.038) * (uTrain * 0.5 + uVal * 0.6) * (0.35 + 1.6 * near) * exp(-max(y - 3.0, 0.0) * 0.4);
  vec2 cell = abs(fract(vec2(vWorld.x * 0.62 + 0.5, vWorld.y * 0.62)) - 0.5);
  c *= 0.55 + 0.45 * smoothstep(0.0, 0.02, 0.5 - max(cell.x, cell.y));
  c += vec3(0.05, 0.11, 0.14) * uVal * near * smoothstep(3.0, 0.0, abs(y - 1.6)) * 0.35;
  float seam = exp(-abs(vWorld.x) * 26.0) * step(y, 4.6);
  c += vec3(1.9, 0.85, 0.12) * seam * uSeal * uClosed;
  if (uMirror > 0.5) c *= 0.30 * exp(-y * 0.5);
  gl_FragColor = vec4(c, 1.0);
}
`;

function createGate(uniforms) {
  const group = new THREE.Group();
  const doors = [-1, 1].map((side) => {
    const door = new THREE.Group();
    [0, 1].forEach((mirror) => {
      const material = new THREE.ShaderMaterial({ vertexShader: GATE_VERTEX, fragmentShader: GATE_FRAGMENT, uniforms: { ...uniforms, uMirror: { value: mirror } } });
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(3.6, 5.2, 0.3), material);
      mesh.position.set(side * 1.8, (mirror ? -1 : 1) * 2.6, 0);
      door.add(mesh);
    });
    group.add(door);
    return { door, side };
  });
  group.position.z = END_Z + 0.75;
  return { group, set: (closed) => doors.forEach(({ door, side }) => { door.position.x = side * (1 - closed) * 3.7; }) };
}

/** 888 light boxes, one per scan of the dataset, each showing a real slice of that scan. */
export function createHall(gpu, { images, json }) {
  const { archive } = json;
  const room = createRoom(gpu);
  const scene = new THREE.Scene();
  const boxes = createLightboxes({
    map: imageTexture(images.archive, { srgb: false }), tiles: archive.groups.map((_, i) => i), columns: archive.columns,
    rows: Math.ceil(archive.groups.length / archive.columns), fade: 0.42,
  });
  const uniforms = { uTrain: { value: 0 }, uVal: { value: 0 }, uClosed: { value: 0 }, uSeal: { value: 1 } };
  const gate = createGate(uniforms);
  scene.add(boxes.group, gate.group);

  const seen = { train: 0, val: 0, test: 0, unused: 0 };
  const random = randomOrder(archive.groups.length, 5);
  const items = archive.groups.map((name, i) => {
    const spot = PLACES[name](seen[name]);
    seen[name] += 1;
    // Boxes switch on in a wave that runs down the hall.
    const wave = name === 'test' ? random[i] : clamp01(-spot.z / 20) * 0.75 + random[i] * 0.25;
    return { group: GROUPS[name], ...spot, wave };
  });

  function light(item, p) {
    const level = [p.train, p.val, p.test, 0][item.group];
    const on = glide(clamp01(level * 1.35 - item.wave * 0.35)) * Math.min(1, level * 1.5);
    const tint = [[0.86, 0.94, 1.02], [0.16, 0.86, 1.25], [1.5, 0.98, 0.52], [0, 0, 0]][item.group];
    return [...tint.map((v) => v * on * p.power), 0];
  }

  return {
    defaults: { ...CAMERA_DEFAULTS, train: 0, val: 0, test: 0, closed: 0, seal: 1, power: 1.25, ty: 1.9, tz: -8, dist: 9 },
    resize: room.resize,
    project: room.view.project,
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      uniforms.uTrain.value = p.train * p.power;
      uniforms.uVal.value = p.val * p.power;
      uniforms.uClosed.value = p.closed;
      uniforms.uSeal.value = p.seal;
      gate.set(p.closed);
      boxes.update((object, i) => {
        const item = items[i];
        object.position.set(item.x, item.y + BOX / 2, item.z);
        object.rotation.y = item.turn;
        object.scale.setScalar(BOX);
        return light(item, p);
      });
      return room.render(renderer, scene, p, time.slot);
    },
  };
}
