import * as THREE from 'three';
import { CYAN, HEX_CYAN } from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { CROP_DEPTH, CROP_WIDTH } from '../config/constants.js';
import { createMipSliceStack } from './shapes.js';

function buildGhostSpecs(augMetrics) {
  const scalePct = Math.round(augMetrics.scale * 100);
  const offsetPct = Math.round(augMetrics.offset * 100);
  return [
    {
      label: 'flip',
      pos: [-3.6, 1.62, -0.3],
      scale: [-0.5, 0.5, 0.5],
      rot: [0.06, 0.35, 0],
    },
    {
      label: 'rotate 3D',
      pos: [-0.65, 1.72, -0.35],
      scale: [0.5, 0.5, 0.5],
      rot: [0.42, 0.65, -0.35],
    },
    {
      label: `scale ±${scalePct}%`,
      pos: [-3.6, -0.05, -0.25],
      scale: [0.5 * (1 + augMetrics.scale), 0.5 * (1 + augMetrics.scale), 0.5 * (1 + augMetrics.scale)],
      rot: [-0.08, 0.25, 0],
    },
    {
      label: `offset ±${offsetPct}%`,
      pos: [-0.65, -0.05, -0.25],
      scale: [0.5, 0.5, 0.5],
      rot: [0.05, 0.2, 0],
      offsetShift: augMetrics.offset,
    },
  ];
}

function createGhostCube(spec, protagonistSlices) {
  const ghost = new THREE.Group();
  ghost.position.set(...spec.pos);

  const cube = new THREE.Group();
  const dimensions = [CROP_WIDTH, CROP_WIDTH, CROP_DEPTH];
  cube.add(
    createEdges(dimensions, CYAN, 0.68),
    createGlassBox(dimensions, CYAN, 0.04),
    createMipSliceStack(protagonistSlices, { width: CROP_WIDTH, depth: CROP_DEPTH, baseOpacity: 0.72 }),
  );
  cube.scale.set(...spec.scale);
  cube.rotation.set(...spec.rot);
  if (spec.offsetShift) {
    const refBox = createEdges(dimensions, CYAN, 0.3);
    refBox.scale.set(...spec.scale);
    refBox.rotation.set(...spec.rot);
    ghost.add(refBox);
    cube.position.set(CROP_WIDTH * spec.offsetShift * 0.65, CROP_WIDTH * spec.offsetShift * 0.65, 0);
  }

  const tag = createLabel(spec.label, HEX_CYAN, 2.0);
  tag.position.set(0, -0.64, 0);
  ghost.add(cube, tag);
  return { ghost, cube, baseRot: spec.rot };
}

/**
 * Beat 04 ghost copies of the real protagonist crop demonstrating the recorded
 * 3D augmentations (flip, rotate, scale ±20%, offset ±10% from `run_summary.json`).
 */
export function createAugmentGhosts({ protagonistSlices, augMetrics }) {
  const group = new THREE.Group();
  const specs = buildGhostSpecs(augMetrics);
  const items = specs.map((spec) => {
    const entry = createGhostCube(spec, protagonistSlices);
    group.add(entry.ghost);
    return entry;
  });

  function update(state, frame) {
    setGroupOpacity(group, state.ghosts);
    if (state.ghosts <= 0.005 || frame.reducedMotion) {
      return;
    }
    items.forEach((item, idx) => {
      const sway = Math.sin(frame.seconds * 0.7 + idx * 1.4) * 0.1;
      item.cube.rotation.y = item.baseRot[1] + sway;
    });
  }

  return { group, update };
}
