import * as THREE from 'three';
import { AMBER, CYAN } from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  glowTexture,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { CANDIDATE_POINT_COUNT } from '../config/constants.js';

const NEEDLE_COORDINATES = new Float32Array([
  -0.83, 0.24, 0,
  2, 1.2, -1.5,
  -2.4, -1.4, 1,
  1.2, -1.8, 2,
  -1.5, 2, -1,
  2.6, -0.4, 1.4,
  0.4, 2.3, 1.8,
]);

function createProceduralCandidatePositions() {
  const candidatePositions = new Float32Array(CANDIDATE_POINT_COUNT * 3);
  for (let pointIndex = 0; pointIndex < CANDIDATE_POINT_COUNT; pointIndex++) {
    new THREE.Vector3()
      .randomDirection()
      .multiplyScalar(3.4 * Math.cbrt(Math.random()))
      .toArray(candidatePositions, pointIndex * 3);
  }
  return candidatePositions;
}

function resolveCloudStyle(hasRealCloud) {
  return hasRealCloud ? { size: 0.105, opacity: 0.8 } : { size: 0.07, opacity: 0.6 };
}

/**
 * Builds Beat 02's candidate point cloud and amber positive needles, using the
 * protagonist scan's real normalized coordinates when available or falling back
 * to the 3,000-point procedural sphere metaphor.
 */
export function createHaystack({ realCloud = null } = {}) {
  const group = new THREE.Group();
  const hasRealCloud = Boolean(realCloud);
  const candidatePositions = hasRealCloud ? realCloud.negativePositions : createProceduralCandidatePositions();
  const needlePositions = hasRealCloud ? realCloud.positivePositions : NEEDLE_COORDINATES;
  const cloudStyle = resolveCloudStyle(hasRealCloud);

  const candidateCloud = new THREE.Points(
    new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(candidatePositions, 3)),
    makeMaterial(
      THREE.PointsMaterial,
      { color: CYAN, size: cloudStyle.size, map: glowTexture, ...ADDITIVE_BLENDING },
      cloudStyle.opacity,
    ),
  );
  const noduleNeedles = new THREE.Points(
    new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(needlePositions, 3)),
    makeMaterial(THREE.PointsMaterial, { color: AMBER, size: 0.45, map: glowTexture, ...ADDITIVE_BLENDING }),
  );
  group.add(candidateCloud, noduleNeedles);

  function update(state, frame) {
    group.scale.setScalar(state.spread);
    group.rotation.y = frame.seconds * 0.03;
    setGroupOpacity(candidateCloud, state.cloud);
    setGroupOpacity(noduleNeedles, state.needles);
  }

  return { group, update };
}
