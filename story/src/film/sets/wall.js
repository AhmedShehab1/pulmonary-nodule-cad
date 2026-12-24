import * as THREE from 'three';
import { clamp01, glide } from '../blend.js';
import { imageTexture } from '../gl.js';
import { createLightboxes, randomOrder } from '../lightboxes.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';

const STEP = 0.5;
const BOX = 0.47;
const LIFT = 0.62;

/**
 * A wall with one film per annotated nodule. A film lights up when the model finds that
 * nodule. `results` is a list of flag lists; `result` walks from one to the next.
 */
function createWall(gpu, { image, meta, results, columns }) {
  const room = createRoom(gpu);
  const scene = new THREE.Scene();
  const count = meta.nodules.length;
  const rows = Math.ceil(count / columns);
  const boxes = createLightboxes({
    map: imageTexture(image, { srgb: false }), tiles: Array.from({ length: count }, (_, i) => i),
    columns: meta.columns, rows: Math.ceil(count / meta.columns),
  });
  scene.add(boxes.group);
  const order = randomOrder(count, 11);
  const spin = randomOrder(count, 29);

  /** How far tile `i` is between dark (0) and lit (1), and how far it has turned. */
  function state(i, p) {
    const step = Math.min(results.length - 2, Math.floor(p.result));
    const local = glide(clamp01((p.result - step) * 1.8 - order[i] * 0.8));
    const [from, to] = [results[Math.max(step, 0)], results[Math.max(step, 0) + 1]];
    return { lit: (from[i] ? 1 - local : 0) + (to[i] ? local : 0), local };
  }

  function place(object, i, p) {
    const [col, row] = [i % columns, Math.floor(i / columns)];
    const { lit, local } = state(i, p);
    object.position.set((col - (columns - 1) / 2) * STEP, LIFT + (rows - 1 - row) * STEP + BOX / 2, 0);
    object.rotation.y = p.flip * Math.PI * 2 * (spin[i] > 0.5 ? 1 : -1) * local;
    object.rotation.z = p.flip * Math.sin(Math.PI * local) * (spin[i] - 0.5) * 0.8;
    object.scale.setScalar(BOX * (1 - 0.12 * p.flip * Math.sin(Math.PI * local)));
    const power = (p.idle + (1 - p.idle) * lit) * p.power;
    const warm = lit * p.power;
    return [0.92 * power + 0.35 * warm, 0.98 * power + 0.20 * warm, 1.06 * power, lit * p.ring];
  }

  return {
    defaults: { ...CAMERA_DEFAULTS, result: 0, flip: 0, power: 1.3, idle: 0.05, ring: 1, ty: 2.2, dist: 7 },
    resize: room.resize,
    project: room.view.project,
    width: columns * STEP,
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      boxes.update((object, i) => place(object, i, p));
      return room.render(renderer, scene, p, time.slot);
    },
  };
}

/** The 77 validation nodules: nothing found, then the balanced run, then the final model. */
export function createStudyWall(gpu, { images, json }) {
  const { nodulesVal, evalBalanced, evalVal } = json;
  const flags = (report) => nodulesVal.found_by_run[report.checkpoint.run_name];
  const none = nodulesVal.nodules.map(() => false);
  return createWall(gpu, { image: images.nodulesVal, meta: nodulesVal, results: [none, flags(evalBalanced), flags(evalVal)], columns: 11 });
}

/** The 105 test nodules, lit by the joined system. */
export function createExamWall(gpu, { images, json }) {
  const { nodulesTest, joinedTest } = json;
  const none = nodulesTest.nodules.map(() => false);
  return createWall(gpu, { image: images.nodulesTest, meta: nodulesTest, results: [none, joinedTest.nodules.map((n) => n.found)], columns: 15 });
}
