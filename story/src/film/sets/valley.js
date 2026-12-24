import * as THREE from 'three';
import { imageTexture } from '../gl.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';
import { createPlates } from './plates.js';

const LEVELS = 5;
const SIDE = [1.5, 1.18, 0.88, 0.62, 0.44]; // pane size falls with the image size of each level
const STEP_X = 1.12;
const STEP_Y = 0.92;
const TOP = 2.5;
const REACH = 5.0;
const FLOOR = -2.15;
const SPACING = 0.17;

/** Encoder levels 0-4 go down on the left, decoder levels 5-8 come up on the right. */
export function levelSpot(level) {
  const depth = level < LEVELS ? level : 2 * (LEVELS - 1) - level;
  const side = level < LEVELS ? -1 : 1;
  const x = level === LEVELS - 1 ? 0 : side * (REACH - depth * STEP_X);
  return { x, y: TOP - depth * STEP_Y, size: SIDE[depth] };
}

/** The middle of the answer pane: the crop is centred on the nodule. */
export const ANSWER_SPOT = new THREE.Vector3(REACH + 1.9, TOP, 0);

const BEAM_FRAGMENT = `
uniform float uWave, uFrom, uTo;
varying vec2 vUv;
void main() {
  float across = exp(-pow((vUv.y - 0.5) * 9.0, 2.0));
  float on = smoothstep(uTo - 0.9, uTo - 0.1, uWave);
  float head = smoothstep(vUv.x - 0.12, vUv.x, on * 1.12) ;
  float tip = exp(-pow((vUv.x - on * 1.1) * 12.0, 2.0)) * step(0.01, on) * step(on, 0.99);
  gl_FragColor = vec4(vec3(0.12, 0.62, 0.95) * across * (head * 0.34 + tip * 3.0 + 0.012), 1.0);
}
`;

function createBeams(wave) {
  const group = new THREE.Group();
  for (let level = 0; level < LEVELS - 1; level++) {
    const from = levelSpot(level);
    const to = levelSpot(2 * (LEVELS - 1) - level);
    const [a, b] = [from.x + from.size * 0.56, to.x - to.size * 0.56];
    const material = new THREE.ShaderMaterial({
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: BEAM_FRAGMENT, uniforms: { uWave: wave, uFrom: { value: level + 1 }, uTo: { value: 9 - level } },
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    });
    const beam = new THREE.Mesh(new THREE.PlaneGeometry(b - a, 0.16), material);
    beam.position.set((a + b) / 2, from.y, 0);
    group.add(beam);
  }
  return group;
}

/** The mirror image of a set of plates in a dark floor. */
function mirrorOf(plates, strength) {
  const { mesh } = plates;
  const material = mesh.material.clone();
  Object.assign(material.uniforms, { ...mesh.material.uniforms, uLight: { value: mesh.material.uniforms.uLight.value.map((v) => v * strength) } });
  const mirror = new THREE.InstancedMesh(mesh.geometry, material, mesh.count);
  mirror.instanceMatrix = mesh.instanceMatrix;
  mirror.frustumCulled = false;
  mirror.scale.y = -1;
  mirror.position.y = 2 * FLOOR;
  return mirror;
}

/** The scout: real feature maps of our nodule's slice, going down to learn what and up to find where. */
export function createValley(gpu, { images, json }) {
  const { deck, level_shapes: shapes } = json.activations.unet;
  const room = createRoom(gpu);
  const scene = new THREE.Scene();
  const texture = (image) => imageTexture(image, { srgb: false });
  const panes = createPlates({ map: texture(images.unetDecks), count: shapes.length * deck, columns: deck, rows: shapes.length });
  const input = createPlates({ map: texture(images.unetInput), count: 7, columns: 7, rows: 1 });
  const output = createPlates({ map: texture(images.unetAnswer), count: 1, columns: 2, rows: 1, order: [1] });
  panes.uniforms.uLight.value = [0.62, 0.90, 1.08];
  panes.uniforms.uEdge.value = 0.22;
  input.uniforms.uEdge.value = 0.25;
  input.uniforms.uGain.value = 2.4;
  output.uniforms.uLight.value = [0.20, 0.85, 1.25];
  output.uniforms.uEdge.value = 0.5;
  const wave = { value: 0 };
  scene.add(panes.mesh, input.mesh, output.mesh, createBeams(wave));
  [panes, input, output].forEach((plates) => scene.add(mirrorOf(plates, 0.22)));

  /** Brightness of something the wave reaches at `at`: dark before, a flash, then steady. */
  const reached = (at) => {
    const d = wave.value - at;
    return 0.05 + 0.75 / (1 + Math.exp(-d * 6)) + 0.9 * Math.exp(-((d * 2.2) ** 2));
  };

  function placePane(object, i) {
    const level = Math.floor(i / deck);
    const n = i % deck;
    const spot = levelSpot(level);
    object.position.set(spot.x, spot.y, ((deck - 1) / 2 - n) * SPACING);
    object.scale.setScalar(spot.size);
    return reached(level + 1) * (n === 0 ? 1 : 0.5 - n * 0.035);
  }

  return {
    defaults: { ...CAMERA_DEFAULTS, wave: 0, dist: 7, ty: 0.6 },
    resize: room.resize,
    project: room.view.project,
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      wave.value = p.wave;
      panes.update(placePane);
      input.update((object, i) => {
        object.position.set(-REACH - 1.9, TOP, (3 - i) * SPACING);
        object.scale.setScalar(1.5);
        return reached(0) * (i === 0 ? 1 : 0.45);
      });
      output.update((object) => {
        object.position.copy(ANSWER_SPOT);
        object.scale.setScalar(1.5);
        return reached(10) * 1.6;
      });
      return room.render(renderer, scene, p, time.slot);
    },
  };
}
