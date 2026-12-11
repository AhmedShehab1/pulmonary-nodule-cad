import * as THREE from 'three';
import { AMBER, CYAN, HEX_AMBER } from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { SPLIT_CUBE_COUNT } from '../config/constants.js';

/**
 * Builds Beat 08's sorted arc of 28 candidate cubes where every 10th cube
 * lifts and shifts from cyan to amber for strided validation.
 */
export function createSplitArc() {
  const group = new THREE.Group();
  const splitCubes = [];
  const cyanColor = new THREE.Color(CYAN);
  const amberColor = new THREE.Color(AMBER);
  const blendedColor = new THREE.Color();

  for (let cubeIndex = 0; cubeIndex < SPLIT_CUBE_COUNT; cubeIndex++) {
    const diameterMm = cubeIndex < 25 ? 32 - cubeIndex * (28 / 24) : 0;
    const size = 0.14 + (diameterMm / 32) * 0.6;
    const angle = (cubeIndex / 27 - 0.5) * 2;
    const cube = createGlassBox([1, 1, 1], CYAN, 0.5, { emissiveIntensity: 0.6 });
    const edges = createEdges([1, 1, 1], CYAN, 1);
    cube.add(edges);
    cube.scale.setScalar(size);
    group.add(cube);
    splitCubes.push({
      cube,
      edges,
      cubeIndex,
      size,
      posX: Math.sin(angle) * 5,
      posZ: 5 - Math.cos(angle) * 5,
    });
  }

  const validationLabel = createLabel('val_stride = 10 → every 10th CT scan → validation', HEX_AMBER, 5);
  validationLabel.position.set(0, 2.3, 0);
  group.add(validationLabel);

  function update(state) {
    setGroupOpacity(group, state.arc);
    splitCubes.forEach(({ cube, edges, cubeIndex, size, posX, posZ }) => {
      const validationLift = cubeIndex % 10 === 0 ? state.lift : 0;
      cube.position.set(posX, size / 2 - 0.2 + validationLift * 1.1, posZ);
      blendedColor.copy(cyanColor).lerp(amberColor, validationLift);
      cube.material.color.copy(blendedColor);
      cube.material.emissive.copy(blendedColor);
      edges.material.color.copy(blendedColor);
    });
  }

  return { group, update };
}
