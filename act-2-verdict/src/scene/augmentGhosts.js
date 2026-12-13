import * as THREE from 'three';
import { CYAN, HEX_AMBER, HEX_CYAN } from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { CROP_DEPTH, CROP_WIDTH } from '../config/constants.js';
import { createMipSliceStack } from './shapes.js';

function buildGhostSpecs(augMetrics) {
  const minScale = (1 - augMetrics.scale).toFixed(1);
  const maxScale = (1 + augMetrics.scale).toFixed(1);
  const shiftHalfWidthPct = Math.round(augMetrics.offset * 100);
  const s = augMetrics.scale;
  return [
    {
      label: '3-axis flip',
      pos: [-3.65, 1.62, -0.3],
      scale: [-0.5, 0.5, 0.5],
      rot: [0.06, 0.32, 0],
      swayAxis: 'y',
    },
    {
      label: 'in-plane rotate',
      pos: [-0.68, 1.68, -0.35],
      scale: [0.5, 0.5, 0.5],
      rot: [0.06, 0.22, 0.58],
      swayAxis: 'z',
    },
    {
      label: `per-axis scale ${minScale}–${maxScale}×`,
      pos: [-3.65, -0.05, -0.25],
      scale: [0.5 * (1 + s), 0.5 * (1 - s * 0.7), 0.5 * (1 + s * 0.4)],
      rot: [-0.06, 0.24, 0],
      swayAxis: 'y',
    },
    {
      label: `shift ±${shiftHalfWidthPct}% half-width`,
      pos: [-0.68, -0.05, -0.25],
      scale: [0.5, 0.5, 0.5],
      rot: [0.05, 0.2, 0],
      offsetShift: augMetrics.offset,
      swayAxis: 'y',
    },
  ];
}

function createGhostCube(spec, protagonistSlices) {
  const ghost = new THREE.Group();
  ghost.position.set(...spec.pos);

  const cube = new THREE.Group();
  const dimensions = [CROP_WIDTH, CROP_WIDTH, CROP_DEPTH];
  cube.add(createEdges(dimensions, CYAN, 0.7), createGlassBox(dimensions, CYAN, 0.04));
  if (protagonistSlices) {
    cube.add(createMipSliceStack(protagonistSlices, { width: CROP_WIDTH, depth: CROP_DEPTH, baseOpacity: 0.72 }));
  }
  cube.scale.set(...spec.scale);
  cube.rotation.set(...spec.rot);
  if (spec.offsetShift) {
    const refBox = createEdges(dimensions, CYAN, 0.3);
    refBox.scale.set(...spec.scale);
    refBox.rotation.set(...spec.rot);
    ghost.add(refBox);
    const halfShift = CROP_WIDTH * 0.5 * spec.offsetShift;
    cube.position.set(halfShift, halfShift, 0);
  }

  const tag = createLabel(spec.label, HEX_CYAN, 2.35);
  tag.position.set(0, -0.64, 0);
  ghost.add(cube, tag);
  return { ghost, cube, baseRot: spec.rot, swayAxis: spec.swayAxis };
}

/**
 * Beat 04 ghost copies of the protagonist crop demonstrating the exact
 * `src/pulmonary_cad/data/augmentation.py` transforms read from `run_summary.json`.
 */
export function createAugmentGhosts({ protagonistSlices, augMetrics }) {
  const group = new THREE.Group();
  let items = [];

  if (augMetrics.available) {
    items = buildGhostSpecs(augMetrics).map((spec) => {
      const entry = createGhostCube(spec, protagonistSlices);
      group.add(entry.ghost);
      return entry;
    });
  } else {
    const missingTag = createLabel('augment config: data missing', HEX_AMBER, 2.9);
    missingTag.position.set(-2.15, 0.85, 0);
    group.add(missingTag);
  }

  function update(state, frame) {
    setGroupOpacity(group, state.ghosts);
    if (state.ghosts <= 0.005 || frame.reducedMotion) {
      return;
    }
    items.forEach((item, idx) => {
      const sway = Math.sin(frame.seconds * 0.7 + idx * 1.4) * 0.1;
      if (item.swayAxis === 'z') {
        item.cube.rotation.z = item.baseRot[2] + sway;
      } else {
        item.cube.rotation.y = item.baseRot[1] + sway;
      }
    });
  }

  return { group, update };
}
