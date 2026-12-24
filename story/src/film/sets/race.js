import * as THREE from 'three';
import { imageTexture } from '../gl.js';
import { createLightboxes } from '../lightboxes.js';
import { CAMERA_DEFAULTS, createRoom } from '../room.js';
import { createPlates } from './plates.js';

const COLUMNS = 20;
const STEP = 0.2;
const BOX = 0.185;
const CENTER = 2.6; // distance of each wall from the middle
const DECK = 24;

/**
 * Two walls of boxes that fill up at the measured speed. On the left the whole scan has to be
 * read again for every single box: the bright line runs through all its slices each time.
 */
export function createRace(gpu, { images, json }) {
  const { cache, scan } = json;
  const total = cache.warm_shuffled_median.samples;
  const speed = [cache.uncached_shuffled.ms_per_sample / 1000, cache.warm_shuffled_median.ms_per_sample / 1000];
  const room = createRoom(gpu);
  const scene = new THREE.Scene();
  // Each box shows one of the 32 pictures of our cut-out.
  const tiles = Array.from({ length: total * 2 }, (_, i) => 10 + ((i * 7) % 14));
  const boxes = createLightboxes({ map: imageTexture(images.crop, { srgb: false }), tiles, columns: 8, rows: 4, fade: 0.9 });
  const { slices } = scan;
  const picks = Array.from({ length: DECK }, (_, i) => Math.round(12 + (i / (DECK - 1)) * (slices.indices.length - 18)));
  const deck = createPlates({
    map: imageTexture(images.slices, { srgb: false }), count: DECK, columns: slices.columns, rows: Math.ceil(slices.indices.length / slices.columns), order: picks,
  });
  deck.uniforms.uEdge.value = 0.05;
  scene.add(boxes.group, deck.mesh);

  /** How many boxes are done `t` seconds after the start. */
  const done = (side, t) => Math.max(0, Math.min(total, Math.floor(t / speed[side])));

  function placeBox(object, i, p) {
    const side = i < total ? 0 : 1;
    const n = i % total;
    const [col, row] = [n % COLUMNS, Math.floor(n / COLUMNS)];
    object.position.set((side ? CENTER : -CENTER) + (col - (COLUMNS - 1) / 2) * STEP, 0.22 + (total / COLUMNS - 1 - row) * STEP, 0);
    object.scale.setScalar(BOX);
    const count = done(side, p.clock);
    const on = n < count ? 1 : 0;
    const fresh = side === 0 ? Math.max(0, 1 - (p.clock - (n + 1) * speed[0]) * 2.2) * on : 0;
    const tint = side ? [0.16, 0.80, 1.15] : [0.92, 0.97, 1.04];
    const base = Math.max(0.02 + on * 1.7 + fresh * 2.4, p.all * 0.9);
    const color = p.all > 0 ? tint.map((v) => v + (0.95 - v) * p.all) : tint;
    return [...color.map((v) => v * base * p.power), 0];
  }

  function placePlate(object, i, p) {
    const busy = p.clock > 0 && done(0, p.clock) < total;
    const phase = busy ? (p.clock / speed[0]) % 1 : 1.4;
    const at = i / (DECK - 1);
    object.position.set(-CENTER, 3.05, 0.9 - at * 1.8);
    object.rotation.x = -0.10;
    object.scale.setScalar(1.35);
    const line = Math.exp(-(((at - phase) * 9) ** 2));
    return (0.018 + line * 0.75) * p.deck;
  }

  return {
    defaults: { ...CAMERA_DEFAULTS, clock: 0, power: 1.1, deck: 1, all: 0, ty: 1.8, dist: 9 },
    resize: room.resize,
    project: room.view.project,
    done,
    render(renderer, p, time) {
      room.view.update(p, room.aspect());
      boxes.update((object, i) => placeBox(object, i, p));
      deck.update((object, i) => placePlate(object, i, p));
      return room.render(renderer, scene, p, time.slot);
    },
  };
}
