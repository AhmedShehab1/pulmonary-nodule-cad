import * as THREE from 'three';
import { AMBER, CYAN } from '../../../presentation/shared/constants.js';
import { ADDITIVE_BLENDING, makeMaterial, setGroupOpacity } from '../../../presentation/shared/materials.js';
import { lerp } from '../../../presentation/shared/math.js';
import { LATTICE_HALF } from '../config/constants.js';

function createLatticeVertices() {
  const vertices = [];
  for (let rowIndex = 0; rowIndex <= 5; rowIndex++) {
    for (let colIndex = 0; colIndex <= 5; colIndex++) {
      const coordA = rowIndex - LATTICE_HALF;
      const coordB = colIndex - LATTICE_HALF;
      const half = LATTICE_HALF;
      vertices.push(
        -half, coordA, coordB, half, coordA, coordB,
        coordA, -half, coordB, coordA, half, coordB,
        coordA, coordB, -half, coordA, coordB, half,
      );
    }
  }
  return vertices;
}

/**
 * Builds Beat 05's anisotropic patient-space lattice that morphs into cubic
 * voxel array coordinates around the amber target sphere.
 */
export function createLattice() {
  const group = new THREE.Group();
  const gridGeometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.Float32BufferAttribute(createLatticeVertices(), 3),
  );
  group.add(
    new THREE.LineSegments(
      gridGeometry,
      makeMaterial(THREE.LineBasicMaterial, { color: CYAN, ...ADDITIVE_BLENDING }, 0.6),
    ),
    new THREE.Mesh(
      new THREE.SphereGeometry(0.28, 16, 16),
      makeMaterial(THREE.MeshStandardMaterial, { color: AMBER, emissive: AMBER, emissiveIntensity: 2 }),
    ),
  );

  function update(state) {
    setGroupOpacity(group, state.lattice);
    group.scale.set(
      lerp(0.47, 0.5, state.morph),
      lerp(0.47, 0.5, state.morph),
      lerp(1.05, 0.5, state.morph),
    );
    group.rotation.set(
      lerp(0.62, 0.28, state.morph),
      lerp(0.78, 0.35 + Math.PI / 2, state.morph),
      0,
    );
  }

  return { group, update };
}
