import * as THREE from 'three';
import { createCamera } from '../camera.js';
import { createTarget, floatTextureFromImage, resizeTarget, texture3d, volumeFromAtlas } from '../gl.js';
import { skyUniforms } from '../glsl.js';
import { LAMPS, MARCH } from '../march.js';
import { createLand } from './land.js';
import { createMarks } from './marks.js';
import { createLeaves, createLightBox } from './plates.js';

const WORLD_PER_MM = 0.01;
const MARCH_SCALE = 0.70; // the scan is soft by nature, so it is marched at a lower resolution than the rest
const BLOCK_BITS = 1; // skip blocks are 2 voxels wide
const BLOCK = 1 << BLOCK_BITS;
const MAX_LEAP = 24;
const CROP_IRC = [32, 48, 48];
const DEG = Math.PI / 180;

/** Resting values. A scene only names what differs. Everything is a number, so scenes blend. */
export const CHEST_DEFAULTS = Object.freeze({
  yaw: 0, pitch: 0.05, roll: 0, dist: 7, tx: 0, ty: 0, tz: 0, fov: 32, px: 0, py: 0, focus: 0, aperture: 0,
  vessels: 0, bones: 0, haze: 0, blush: 0, key: 1, ambient: 1, glow: 0,
  lamp: 0, lamps: 0, nodule: 0, ball: 0, sheetX: 0, sheetY: 0, sheetZ: 0, sheetXOn: 0, sheetYOn: 0, sheetZOn: 0,
  rest: 1, hole: 0, cube: 0, cubeFill: 0, lift: 0, spin: 0, leaves: 0, leaf: 16,
  film: 0, flicker: 0, fly: 0, plate: 0, alone: 0,
  land: 0, rise: 0, clip: 0, day: 0, sunHeight: 9, sunTurn: 0,
  suspects: 0, turn: 0, suspectGlow: 1, spots: 0, sweep: 9, drop: 0, ring: 0,
});

/** Blocks of the volume that hold any vessel (first map) or bone (second map). */
function busyBlocks(data, [, rows, cols], size) {
  const maps = [0, 1].map(() => new Uint8Array(size[0] * size[1] * size[2]));
  for (let i = 0; i < data.length / 2; i++) {
    const [density, lung] = [data[2 * i], data[2 * i + 1]];
    const vessel = density > 50 && lung > 80;
    const bone = density > 192 && lung < 225;
    if (vessel || bone) {
      const row = Math.floor(i / cols);
      const at = ((Math.floor(row / rows) >> BLOCK_BITS) * size[1] + ((row % rows) >> BLOCK_BITS)) * size[2] + ((i % cols) >> BLOCK_BITS);
      maps[0][at] |= Number(vessel);
      maps[1][at] |= Number(bone);
    }
  }
  return maps;
}

/**
 * Distance, in blocks, from every block to the nearest busy one, counting diagonal steps as
 * one. Two sweeps with the 13 neighbours already visited give the exact answer.
 */
function distanceToBusy(busy, [depth, rows, cols]) {
  // One block of padding on every side keeps the sweeps free of edge cases.
  const [w, h] = [cols + 2, rows + 2];
  const far = new Uint8Array(w * h * (depth + 2)).fill(MAX_LEAP);
  const inside = [];
  for (let i = 0; i < busy.length; i++) {
    const row = Math.floor(i / cols);
    const at = ((Math.floor(row / rows) + 1) * h + (row % rows) + 1) * w + (i % cols) + 1;
    inside.push(at);
    far[at] = busy[i] ? 0 : MAX_LEAP;
  }
  const before = [-1, 0, 1].flatMap((k) => [-1, 0, 1].flatMap((r) => [-1, 0, 1].map((c) => (k * h + r) * w + c))).filter((step) => step < 0);
  const relax = (at, direction) => {
    let best = far[at];
    before.forEach((step) => { best = Math.min(best, far[at + step * direction] + 1); });
    far[at] = best;
  };
  inside.forEach((at) => relax(at, 1));
  for (let i = inside.length - 1; i >= 0; i--) {
    relax(inside[i], -1);
  }
  return inside.map((at) => far[at]);
}

/** For each block, how many blocks a ray may jump before it could meet a vessel (red) or bone (green). */
function skipMap(data, shape) {
  const size = shape.map((n) => Math.ceil(n / BLOCK));
  const [vessels, bones] = busyBlocks(data, shape, size).map((busy) => distanceToBusy(busy, size));
  const out = new Uint8Array(vessels.length * 2);
  vessels.forEach((d, i) => { out[2 * i] = d; out[2 * i + 1] = bones[i]; });
  const texture = texture3d(out, [size[2], size[1], size[0]], 2);
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  return texture;
}

export function createSpace(scan) {
  const [slices, rows, cols] = scan.shape_irc;
  const [sx, sy, sz] = scan.spacing_xyz_mm;
  const half = new THREE.Vector3(cols * sx, slices * sz, rows * sy).multiplyScalar(WORLD_PER_MM / 2);
  /** World position of a (fractional) voxel `[index, row, col]`. */
  const fromVoxel = ([index, row, col]) => new THREE.Vector3(
    ((col / cols) * 2 - 1) * half.x, ((index / slices) * 2 - 1) * half.y, (1 - (row / rows) * 2) * half.z,
  );
  const fromMm = ([x, y, z]) => {
    const [ox, oy, oz] = scan.origin_xyz_mm;
    return fromVoxel([(z - oz) / sz, (y - oy) / sy, (x - ox) / sx]);
  };
  return { half, fromVoxel, fromMm, sliceHeight: (index) => ((index / slices) * 2 - 1) * half.y };
}

function createMarchPass(gpu, { images, json }, space) {
  const { scan, film } = json;
  const volume = volumeFromAtlas(images.volumeHu, scan.volume, 1).image.data;
  const lung = volumeFromAtlas(images.volumeLung, scan.volume, 1).image.data;
  const both = new Uint8Array(volume.length * 2);
  volume.forEach((v, i) => { both[2 * i] = v; both[2 * i + 1] = lung[i]; });
  const [depth, rows, cols] = scan.volume.shape_irc;
  const { detail } = film;
  const detailHalf = detail.shape_irc.map((n) => (n * detail.voxel_mm * WORLD_PER_MM) / 2);
  return gpu.pass(MARCH, {
    uSceneColor: null, uSceneDepth: null,
    uVol: texture3d(both, [cols, rows, depth], 2),
    uSkip: skipMap(both, scan.volume.shape_irc), uBlock: BLOCK * scan.volume.voxel_mm * WORLD_PER_MM * 0.98,
    uLight: volumeFromAtlas(images.filmLight, film.light, 3),
    uDet: volumeFromAtlas(images.filmDetail, detail, 2),
    uDetLight: volumeFromAtlas(images.filmDetailLight, detail.light, 3),
    uHalf: space.half, uDetC: space.fromVoxel(detail.center_irc),
    uDetH: new THREE.Vector3(detailHalf[2], detailHalf[0], detailHalf[1]),
    uEye: new THREE.Vector3(), uBasis: new THREE.Matrix3(), uLens: [1, 1], uShift: [0, 0], uClip: [0.02, 60],
    uVessels: 0, uBones: 0, uHaze: 0, uClose: 0, uStep: 0.007, uGrow: 0.0016, uSeed: 0, uDay: 0, uNightGlow: 0,
    uKey: [2.6, 2.4, 2.1], uKeyDir: new THREE.Vector3(0.48, 0.62, 0.62).normalize(),
    uAbove: [0.42, 0.52, 0.66], uBelow: [0.16, 0.13, 0.12], uRim: [0.30, 0.42, 0.55],
    uDeep: [0.40, 0.13, 0.11], uPale: [0.92, 0.72, 0.62], uHazeColor: [0.20, 0.34, 0.46],
    uSheetAt: new THREE.Vector3(), uSheetOn: new THREE.Vector3(), uSheetColor: [0.10, 0.62, 0.95],
    uLamp: Array.from({ length: LAMPS }, () => new THREE.Vector4()), uLampColor: [1.0, 0.52, 0.14],
    uHoleC: space.fromVoxel(scan.nodule.center_irc),
    uHoleH: new THREE.Vector3(CROP_IRC[2] * scan.spacing_xyz_mm[0], CROP_IRC[0] * scan.spacing_xyz_mm[2], CROP_IRC[1] * scan.spacing_xyz_mm[1])
      .multiplyScalar(WORLD_PER_MM / 2),
    uCubeC: new THREE.Vector3(), uCubeTurn: new THREE.Matrix3(), uLineColor: [0.16, 0.72, 1.0],
    uRest: 1, uScene: 0, uHole: 0, uCube: 0, uCubeFill: 0, uNodule: 0, uLampCount: 0, uBall: 0, uBallC: space.fromMm(scan.nodule.annotation_xyz_mm),
    uNoduleR: scan.nodule.diameter_mm * WORLD_PER_MM / 2,
    ...Object.fromEntries(Object.entries(skyUniforms()).map(([key, { value }]) => [key, value])),
  });
}

function suspectPoints(candidates, space) {
  const random = mulberry(7);
  return candidates.candidates.map(([x, y, z, positive]) => ({ at: space.fromMm([x, y, z]), info: [random(), positive, 0, 0] }));
}

function mulberry(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The scout's real spots in our patient, ranked by the judge's score. */
function spotPoints(joined, space) {
  const { candidates } = joined.protagonist_scan;
  const { threshold } = joined.headline;
  const order = candidates.map((_, i) => i).sort((a, b) => candidates[a][5] - candidates[b][5]);
  const rank = new Map(order.map((i, n) => [i, n / candidates.length]));
  return candidates.map(([x, y, z, , , score, hit], i) => ({
    at: space.fromMm([x, y, z]), info: [0, hit ? 1 : 0, rank.get(i), score > threshold ? 1 : 0],
  }));
}

/** Enlarges the marched picture with a sharp bicubic filter (Catmull-Rom in nine reads). */
const COPY = `
layout(location = 0) out vec4 o;
uniform sampler2D uColor;
void main() {
  vec2 size = vec2(textureSize(uColor, 0)), p = vUv * size, c = floor(p - 0.5) + 0.5, f = p - c;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f), w12 = w1 + w2;
  vec2 a = (c - 1.0) / size, b = (c + w2 / w12) / size, d = (c + 2.0) / size;
  vec3 s = texture(uColor, vec2(b.x, a.y)).rgb * w12.x * w0.y + texture(uColor, vec2(a.x, b.y)).rgb * w0.x * w12.y
    + texture(uColor, b).rgb * w12.x * w12.y + texture(uColor, vec2(d.x, b.y)).rgb * w3.x * w12.y
    + texture(uColor, vec2(b.x, d.y)).rgb * w12.x * w3.y;
  float w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  o = vec4(max(s / w, 0.0), 1.0);
}
`;

/** The patient, and everything that happens inside the patient. */
export function createChest(gpu, assets) {
  const { images, json } = assets;
  const { scan, film } = json;
  const space = createSpace(scan);
  const hero = space.fromVoxel(scan.nodule.center_irc);
  const view = createCamera();
  const march = createMarchPass(gpu, assets, space);
  const copy = gpu.pass(COPY, { uColor: null });
  const targets = { mesh: createTarget({ depth: true }), march: createTarget({ count: 2 }), out: createTarget() };

  const solid = new THREE.Scene();
  const box = createLightBox({ image: images.slices, scan, films: film.films, sliceHeight: space.sliceHeight, width: space.half.x * 2 });
  const sky = skyUniforms();
  const land = createLand({
    map: floatTextureFromImage(images.filmLand, film.land.hu_window), width: space.half.x * 2, base: space.sliceHeight(film.land.slice), sky,
  });
  solid.add(box.group, land.mesh);

  const bright = new THREE.Scene();
  const suspects = createMarks({ points: suspectPoints(json.candidates, space), size: 0.10, bracket: false });
  const spots = createMarks({ points: spotPoints(json.joinedTest, space), size: 0.15, bracket: true });
  const leaves = createLeaves({ image: images.crop, count: 32, tile: 0.40 });
  bright.add(suspects.mesh, spots.mesh, leaves.mesh);

  const others = scan.annotated_nodules
    .map((n) => space.fromVoxel(n.center_irc))
    .filter((p) => p.distanceTo(hero) > 0.03);
  const cube = new THREE.Vector3();
  let size = { width: 4, height: 4 };

  function resize(width, height) {
    size = { width, height };
    resizeTarget(targets.mesh, width, height);
    targets.out.setSize(width, height);
    targets.march.setSize(Math.round(width * MARCH_SCALE), Math.round(height * MARCH_SCALE));
  }

  function setSky(p, time) {
    const turn = p.sunTurn * DEG;
    const tall = p.sunHeight * DEG;
    const sun = [Math.sin(turn) * Math.cos(tall), Math.sin(tall), -Math.cos(turn) * Math.cos(tall)];
    [sky, march.u].forEach((u) => { u.uSun.value = sun; u.uSkyTime.value = time; });
  }

  function setLamps(p) {
    march.u.uLampCount.value = p.lamps > 0.002 ? LAMPS : Number(p.lamp > 0.002);
    march.u.uNodule.value = p.nodule;
    march.u.uBall.value = p.ball;
    march.u.uLamp.value.forEach((lamp, i) => {
      const at = i === 0 ? hero : others[i - 1];
      const power = i === 0 ? Math.max(p.lamp, p.lamps * 0.8) : p.lamps * 0.8;
      lamp.set(...(at ? at.toArray() : [0, 0, 0]), at ? power : 0);
    });
  }

  function setCube(p) {
    cube.copy(hero).addScaledVector(view.forward, -0.42 * p.lift).addScaledVector(view.right, 0.05 * p.lift).addScaledVector(view.up, 0.04 * p.lift);
    march.u.uCubeC.value.copy(cube);
    const turn = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(p.spin * 0.35, p.spin, 0));
    march.u.uCubeTurn.value.setFromMatrix4(turn);
    march.u.uHole.value = p.hole;
    march.u.uRest.value = p.rest;
    march.u.uCube.value = p.cube;
    march.u.uCubeFill.value = p.cubeFill;
  }

  function setMarch(p) {
    const { u } = march;
    u.uSceneColor.value = targets.mesh.texture;
    u.uSceneDepth.value = targets.mesh.depthTexture;
    u.uEye.value.copy(view.eye);
    u.uBasis.value.copy(view.basis);
    u.uLens.value = view.lens;
    u.uShift.value = view.shift;
    u.uVessels.value = p.vessels;
    u.uBones.value = p.bones;
    u.uHaze.value = p.haze;
    const reach = view.eye.distanceTo(hero);
    u.uClose.value = Math.max(Math.min(1, Math.max(0, (2.6 - reach) / 0.8)), p.cubeFill > 0 ? 1 : 0);
    u.uStep.value = 0.0100 - 0.0060 * Math.min(1, Math.max(0, (1.9 - reach) / 0.9));
    u.uGrow.value = 0.0016 + 0.0026 * Math.min(1, p.aperture / 0.03);
    u.uDay.value = p.day;
    u.uNightGlow.value = p.glow;
    u.uKey.value = [2.7, 2.45, 2.1].map((v) => v * p.key);
    u.uAbove.value = [0.42, 0.52, 0.66].map((v) => v * p.ambient);
    u.uBelow.value = [0.16, 0.13, 0.12].map((v) => v * p.ambient);
    u.uRim.value = [0.30, 0.42, 0.55].map((v) => v * p.ambient);
    u.uSheetAt.value.set(p.sheetX, p.sheetY, p.sheetZ);
    u.uSheetOn.value.set(p.sheetXOn, p.sheetYOn, p.sheetZOn);
  }

  function setMarks(p) {
    [suspects, spots].forEach(({ u }) => {
      u.uPixels.value = size.height / (2 * view.lens[1]);
      [, u.uDepth.value] = targets.march.textures;
    });
    suspects.mesh.visible = p.suspects > 0.0005;
    suspects.u.uCount.value = p.suspects;
    suspects.u.uTurn.value = p.turn;
    suspects.u.uGlow.value = p.suspectGlow;
    spots.mesh.visible = p.spots > 0.003;
    spots.u.uGlow.value = p.spots;
    spots.u.uSweep.value = p.sweep;
    spots.u.uDrop.value = p.drop;
    spots.u.uRing.value = p.ring;
    leaves.update(p, view, cube);
  }

  /** Draws the set for parameters `p` at `time` seconds; returns its picture and depth. */
  function render(renderer, p, time) {
    const camera = view.update(p, size.width / size.height);
    setSky(p, time.scene);
    setLamps(p);
    setCube(p);
    box.update(p, time.beat);
    land.update(p, view.eye);
    const anySolid = box.group.visible || land.mesh.visible;
    if (anySolid) {
      renderer.setRenderTarget(targets.mesh);
      renderer.setClearColor(0x000000, 1);
      renderer.clear();
      renderer.render(solid, camera);
    }
    march.u.uScene.value = Number(anySolid);
    setMarch(p);
    march.render(targets.march);
    [copy.u.uColor.value] = targets.march.textures;
    copy.render(targets.out);
    setMarks(p);
    renderer.render(bright, camera);
    return { color: targets.out.texture, depth: targets.march.textures[1], focus: p.focus > 0 ? p.focus : p.dist };
  }

  return { defaults: CHEST_DEFAULTS, resize, render, project: (point) => view.project(point === 'cube' ? cube : point) };
}
