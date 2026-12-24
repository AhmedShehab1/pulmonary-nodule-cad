import * as THREE from 'three';
import { imageTexture } from '../gl.js';

const COLUMNS = 5;
const CELL = 0.9;
const TILE = 0.86;

const PLATE_VERTEX = `
attribute vec4 aTile;
attribute float aGlow;
varying vec2 vTile;
varying vec2 vLocal;
varying float vGlow;
void main() {
  vLocal = uv;
  vTile = aTile.xy + vec2(uv.x, uv.y) * aTile.zw;
  vGlow = aGlow;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(position, 1.0);
}
`;

const PLATE_FRAGMENT = `
uniform sampler2D uMap;
uniform vec3 uLight;
uniform float uGain, uEdge, uFloor;
varying vec2 vTile;
varying vec2 vLocal;
varying float vGlow;
void main() {
  float c = texture2D(uMap, vTile).r;
  vec2 b = min(vLocal, 1.0 - vLocal);
  float edge = 1.0 - smoothstep(0.0, 0.006, min(b.x, b.y));
  float shown = max(c * c * uGain - uFloor, 0.0);
  gl_FragColor = vec4(uLight * (shown + edge * uEdge) * vGlow, 1.0);
}
`;

/** Many textured plates that glow like film in front of a lamp; each has its own transform. */
export function createPlates({ map, count, columns, rows, order }) {
  const geometry = new THREE.PlaneGeometry(1, 1);
  const tiles = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const n = order ? order[i] : i;
    tiles.set([(n % columns) / columns, 1 - (Math.floor(n / columns) + 1) / rows, 1 / columns, 1 / rows], i * 4);
  }
  geometry.setAttribute('aTile', new THREE.InstancedBufferAttribute(tiles, 4));
  const glow = new THREE.InstancedBufferAttribute(new Float32Array(count).fill(1), 1);
  geometry.setAttribute('aGlow', glow);
  const material = new THREE.ShaderMaterial({
    vertexShader: PLATE_VERTEX,
    fragmentShader: PLATE_FRAGMENT,
    uniforms: {
      uMap: { value: map }, uLight: { value: [0.86, 0.95, 1.05] }, uGain: { value: 1.4 }, uEdge: { value: 0 }, uFloor: { value: 0 },
    },
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const mesh = new THREE.InstancedMesh(geometry, material, count);
  mesh.frustumCulled = false;
  const pose = new THREE.Object3D();

  /** `place(object, i)` sets the transform of plate `i` and returns its brightness. */
  function update(place) {
    for (let i = 0; i < count; i++) {
      pose.position.set(0, 0, 0);
      pose.rotation.set(0, 0, 0);
      pose.scale.setScalar(1);
      glow.array[i] = place(pose, i);
      pose.updateMatrix();
      mesh.setMatrixAt(i, pose.matrix);
    }
    glow.needsUpdate = true;
    mesh.instanceMatrix.needsUpdate = true;
  }
  return { mesh, update, uniforms: material.uniforms };
}

const PANEL_FRAGMENT = `
uniform float uPower;
uniform vec2 uSize;
varying vec2 vUv;
void main() {
  vec2 p = (vUv - 0.5) * uSize;
  float tubes = 0.0;
  for (int i = 0; i < 4; i++) { float d = p.x - (float(i) - 1.5) * 1.18; tubes += exp(-d * d * 5.0); }
  float side = smoothstep(0.0, 0.12, min(vUv.x, 1.0 - vUv.x)) * smoothstep(0.0, 0.14, min(vUv.y, 1.0 - vUv.y));
  gl_FragColor = vec4(vec3(0.80, 0.93, 1.06) * (0.55 + 0.55 * tubes) * (0.6 + 0.4 * side) * uPower, 1.0);
}
`;

const WALL_FRAGMENT = `
uniform float uPower;
uniform vec2 uPanel;
varying vec3 vWorld;
void main() {
  vec2 q = max(abs(vWorld.xy) - uPanel * 0.5, 0.0);
  float d = length(q);
  float light = 0.20 / (1.0 + d * d * 2.6) * exp(-d * 0.35);
  float grain = 0.94 + 0.06 * fract(sin(dot(floor(vWorld.xy * 90.0), vec2(12.98, 78.23))) * 43758.5);
  gl_FragColor = vec4(vec3(0.42, 0.52, 0.60) * light * grain * uPower, 1.0);
}
`;

const PASS_UV = 'varying vec2 vUv; varying vec3 vWorld; void main() { vUv = uv; vWorld = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0); }';

function createBox(panel) {
  const group = new THREE.Group();
  const power = { value: 0 };
  const shaded = (size, z, fragmentShader, uniforms) => {
    const material = new THREE.ShaderMaterial({ vertexShader: PASS_UV, fragmentShader, uniforms: { uPower: power, ...uniforms } });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(...size), material);
    mesh.position.z = z;
    group.add(mesh);
  };
  shaded([26, 16], -0.32, WALL_FRAGMENT, { uPanel: { value: panel } });
  shaded(panel, -0.03, PANEL_FRAGMENT, { uSize: { value: panel } });
  const dark = new THREE.MeshBasicMaterial({ color: 0x020303 });
  const steel = new THREE.MeshBasicMaterial({ color: 0x0b0e10 });
  const bar = (size, x, y, material = steel) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
    mesh.position.set(x, y, 0.0);
    group.add(mesh);
  };
  const [w, h] = panel;
  bar([w + 0.36, 0.18, 0.3], 0, h / 2 + 0.09);
  bar([w + 0.36, 0.26, 0.3], 0, -h / 2 - 0.13);
  bar([0.18, h + 0.4, 0.3], -w / 2 - 0.09, 0);
  bar([0.18, h + 0.4, 0.3], w / 2 + 0.09, 0);
  const film = new THREE.Mesh(new THREE.PlaneGeometry(COLUMNS * CELL + 0.04, 4 * CELL + 0.04), dark);
  film.position.z = -0.015;
  group.add(film);
  return { group, power };
}

/** World position of a voxel `[index, row, col]` on the film sheet of the light box. */
export function pointOnSheet({ films, scan }, [index, row, col]) {
  const i = [...films].sort((a, b) => b - a).indexOf(index);
  const size = scan.shape_irc[1];
  return new THREE.Vector3(
    ((i % COLUMNS) - 2) * CELL + (col / size - 0.5) * TILE,
    (1.5 - Math.floor(i / COLUMNS)) * CELL + (0.5 - row / size) * TILE,
    0.01,
  );
}

/** A fluorescent tube that stutters before it catches. */
function flicker(t) {
  if (t > 1.9) {
    return 1 + 0.012 * Math.sin(t * 61) + 0.008 * Math.sin(t * 23.7);
  }
  const steps = [[0.25, 0], [0.33, 0.7], [0.42, 0.04], [0.8, 0.0], [0.86, 0.9], [0.97, 0.1], [1.05, 0.75], [1.32, 0.22], [1.5, 0.95], [1.62, 0.6]];
  const step = steps.find(([until]) => t < until);
  return step ? step[1] : 0.8 + 0.2 * ((t - 1.62) / 0.28);
}

const smooth = (x) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };

/**
 * The reading-room light box: one film sheet with 20 real slices of the scan. `fly` lifts the
 * pictures off and lays each one at its true height in the body. `alone` darkens every film
 * except the one with our nodule.
 */
export function createLightBox({ image, scan, films, sliceHeight, width }) {
  const { slices } = scan;
  const order = [...films].sort((a, b) => b - a).map((index) => slices.indices.indexOf(index));
  const rows = Math.ceil(slices.indices.length / slices.columns);
  const plates = createPlates({
    map: imageTexture(image, { srgb: false }), count: order.length, columns: slices.columns, rows, order,
  });
  const box = createBox([COLUMNS * CELL + 0.26, 4 * CELL + 0.26]);
  const group = new THREE.Group();
  group.add(box.group, plates.mesh);

  function place(object, i, { fly, plate, alone }) {
    const p = smooth((fly * 1.7 - (i / order.length) * 0.7));
    const [col, row] = [i % COLUMNS, Math.floor(i / COLUMNS)];
    const lift = Math.sin(Math.PI * p) * 1.1;
    const at = (from, to) => from + (to - from) * p;
    object.position.set(at((col - 2) * CELL, 0), at((1.5 - row) * CELL, sliceHeight(slices.indices[order[i]])), at(0, 0) + lift);
    object.rotation.x = at(0, Math.PI / 2);
    object.scale.setScalar(at(TILE, width));
    const ours = slices.indices[order[i]] === scan.nodule.center_irc[0];
    return plate * at(1, 0.30) * (ours ? 1 : 1 - 0.95 * alone);
  }

  function update(p, t) {
    box.group.visible = p.film > 0.003;
    plates.mesh.visible = p.plate > 0.003;
    group.visible = box.group.visible || plates.mesh.visible;
    box.power.value = p.film * (p.flicker > 0.5 ? flicker(t) : flicker(9 + t)) * 1.7;
    const tube = p.fly > 0.02 ? 1 : box.power.value / 1.7;
    plates.uniforms.uGain.value = 1.9 * tube;
    plates.uniforms.uEdge.value = 0.12 * smooth(p.fly * 3);
    plates.uniforms.uFloor.value = 0.05 * p.fly;
    if (plates.mesh.visible) {
      plates.update((object, i) => place(object, i, p));
    }
  }

  return { group, update };
}

/** The 32 slices of the cut-out box, standing in a row that can be leafed through like records. */
export function createLeaves({ image, count, tile }) {
  const plates = createPlates({ map: imageTexture(image, { srgb: false }), count, columns: 8, rows: count / 8 });
  plates.uniforms.uGain.value = 2.6;
  plates.uniforms.uEdge.value = 0.35;
  const spread = new THREE.Vector3();

  function update(p, view, center) {
    plates.mesh.visible = p.leaves > 0.003;
    if (!plates.mesh.visible) {
      return;
    }
    const face = new THREE.Matrix4().makeBasis(view.right, view.up, view.forward.clone().negate());
    const turn = new THREE.Quaternion().setFromRotationMatrix(face);
    const lean = new THREE.Quaternion();
    const axis = new THREE.Vector3(0, 1, 0);
    plates.update((object, i) => {
      const d = i - p.leaf;
      const side = Math.max(-1, Math.min(1, d * 1.4));
      const far = Math.max(0, Math.abs(d) - 0.7);
      const x = (side * tile * 0.62 + Math.sign(d) * far * tile * 0.115) * p.leaves;
      const z = -Math.abs(side) * tile * 0.5 - far * tile * 0.03;
      spread.copy(center).addScaledVector(view.right, x).addScaledVector(view.forward, -z);
      object.position.copy(spread);
      object.quaternion.copy(turn).multiply(lean.setFromAxisAngle(axis, -side * 1.12));
      object.scale.setScalar(tile);
      return p.leaves * (1 - 0.72 * Math.abs(side)) * Math.max(0.12, 1 - far * 0.045);
    });
  }
  return { mesh: plates.mesh, update };
}
