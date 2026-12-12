import * as THREE from 'three';
import { AMBER, CYAN } from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  createEdges,
  createGlassBox,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import {
  CROP_DEPTH,
  CROP_PULL_TARGET,
  CROP_SLICES,
  CROP_WIDTH,
} from '../config/constants.js';

const REAL_CROP_DISPLAY_COLOR = new THREE.Color(2.4, 2.5, 2.65);

function resolveCropSliceStyle(hasRealSlices, distanceFromCenter) {
  if (hasRealSlices) {
    return {
      color: REAL_CROP_DISPLAY_COLOR,
      opacity: 0.88 - distanceFromCenter * 0.35,
    };
  }
  return {
    color: 0xffffff,
    opacity: 0.75 - distanceFromCenter * 0.4,
  };
}

/**
 * Builds Beat 06's surgical 3D crop volume that detaches from the CT stack's
 * nodule coordinates and pulls forward toward the camera.
 */
export function createCrop({ cropTexture, cropSliceTextures = null }) {
  const group = new THREE.Group();
  const dimensions = [CROP_WIDTH, CROP_WIDTH, CROP_DEPTH];
  group.add(
    createEdges(dimensions, CYAN, 1),
    createGlassBox(dimensions, CYAN, 0.1),
  );

  const hasRealSlices = Array.isArray(cropSliceTextures);
  for (let sliceIndex = 0; sliceIndex < CROP_SLICES; sliceIndex++) {
    const distanceFromCenter = Math.abs(sliceIndex - (CROP_SLICES - 1) / 2) / 3.5;
    const sliceTexture = hasRealSlices ? cropSliceTextures[sliceIndex] : cropTexture;
    const sliceStyle = resolveCropSliceStyle(hasRealSlices, distanceFromCenter);
    const slice = new THREE.Mesh(
      new THREE.PlaneGeometry(CROP_WIDTH * 0.94, CROP_WIDTH * 0.94),
      makeMaterial(
        THREE.MeshBasicMaterial,
        { map: sliceTexture, color: sliceStyle.color, ...ADDITIVE_BLENDING },
        sliceStyle.opacity,
      ),
    );
    slice.position.z = (sliceIndex - (CROP_SLICES - 1) / 2) * ((CROP_DEPTH * 0.9) / (CROP_SLICES - 1));
    group.add(slice);
  }

  group.add(
    new THREE.Mesh(
      new THREE.SphereGeometry(0.035, 16, 16),
      makeMaterial(THREE.MeshStandardMaterial, {
        color: AMBER,
        emissive: AMBER,
        emissiveIntensity: 3,
      }),
    ),
  );

  const pullTarget = new THREE.Vector3(...CROP_PULL_TARGET);

  function update(state, frame) {
    group.position.lerpVectors(frame.noduleWorldPosition, pullTarget, state.pull);
    group.scale.setScalar(1 + state.pull * 0.6);
    group.rotation.set(
      frame.stackRotation.x * (1 - state.pull),
      frame.stackRotation.y * (1 - state.pull) + state.pull * 0.35,
      0,
    );
    setGroupOpacity(group, state.crop);
  }

  return { group, update };
}
