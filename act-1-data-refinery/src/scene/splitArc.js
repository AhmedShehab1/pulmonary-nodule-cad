import * as THREE from 'three';
import { AMBER, CYAN, HEX_AMBER } from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { SPLIT_CUBE_COUNT } from '../config/constants.js';

const SCAN_CUBE_SIZE = 0.27;
const SCAN_ARC_SPAN = 1.8;
const SCAN_BASE_Y = SCAN_CUBE_SIZE / 2 - 0.2;

/**
 * Builds Beat 08's sorted arc of 28 equal-size CT scan cubes (ordered by
 * `series_uid`) where every 10th scan lifts and shifts from cyan to amber,
 * matching `_split_by_series(..., val_stride=10)`.
 */
export function createSplitArc() {
  const group = new THREE.Group();
  const splitCubes = [];
  const cyanColor = new THREE.Color(CYAN);
  const amberColor = new THREE.Color(AMBER);
  const blendedColor = new THREE.Color();

  for (let scanIndex = 0; scanIndex < SPLIT_CUBE_COUNT; scanIndex++) {
    const angle = (scanIndex / (SPLIT_CUBE_COUNT - 1) - 0.5) * SCAN_ARC_SPAN;
    const cube = createGlassBox([1, 1, 1], CYAN, 0.5, { emissiveIntensity: 0.6 });
    const edges = createEdges([1, 1, 1], CYAN, 1);
    cube.add(edges);
    cube.scale.setScalar(SCAN_CUBE_SIZE);
    group.add(cube);
    splitCubes.push({
      cube,
      edges,
      scanIndex,
      posX: Math.sin(angle) * 5,
      posZ: 5 - Math.cos(angle) * 5,
    });
  }

  const validationLabel = createLabel('sorted(series_uid) · every 10th CT scan → validation', HEX_AMBER, 5);
  validationLabel.position.set(0, 2.3, 0);
  group.add(validationLabel);

  function update(state) {
    setGroupOpacity(group, state.arc);
    splitCubes.forEach(({ cube, edges, scanIndex, posX, posZ }) => {
      const validationLift = scanIndex % 10 === 0 ? state.lift : 0;
      cube.position.set(posX, SCAN_BASE_Y + validationLift * 1.1, posZ);
      blendedColor.copy(cyanColor).lerp(amberColor, validationLift);
      cube.material.color.copy(blendedColor);
      cube.material.emissive.copy(blendedColor);
      edges.material.color.copy(blendedColor);
    });
  }

  return { group, update };
}
