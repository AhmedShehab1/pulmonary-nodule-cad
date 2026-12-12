import * as THREE from 'three';
import { AMBER } from '../../../presentation/shared/constants.js';
import { ADDITIVE_BLENDING, makeMaterial, setGroupOpacity } from '../../../presentation/shared/materials.js';
import { CT_SIZE, NODULE_PIXEL, SLICE_COUNT } from '../config/constants.js';

/**
 * Creates the floating 14-slice axial CT stack and its pulsing amber nodule.
 * Must be updated first each frame because it populates `frame.noduleWorldPosition`
 * and `frame.stackRotation` consumed by the amber key light and surgical crop.
 */
export function createCtStack({ stackTexture }) {
  const group = new THREE.Group();
  const stackGroup = new THREE.Group();
  const stackSlices = [];

  for (let sliceIndex = 0; sliceIndex < SLICE_COUNT; sliceIndex++) {
    const slice = new THREE.Mesh(
      new THREE.PlaneGeometry(4, 4),
      makeMaterial(THREE.MeshBasicMaterial, { map: stackTexture, ...ADDITIVE_BLENDING }, 0.34),
    );
    stackGroup.add(slice);
    stackSlices.push(slice);
  }

  const noduleLocalPosition = new THREE.Vector3(
    (NODULE_PIXEL.pixelX / CT_SIZE - 0.5) * 4,
    (0.5 - NODULE_PIXEL.pixelY / CT_SIZE) * 4,
    0,
  );
  const noduleGroup = new THREE.Group();
  const noduleSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.1, 24, 24),
    makeMaterial(THREE.MeshStandardMaterial, {
      color: AMBER,
      emissive: AMBER,
      emissiveIntensity: 2.4,
      roughness: 0.4,
    }),
  );
  noduleSphere.position.copy(noduleLocalPosition);
  noduleGroup.add(noduleSphere);
  group.add(stackGroup, noduleGroup);

  function update(state, frame) {
    stackSlices.forEach((slice, sliceIndex) => {
      slice.position.z = (sliceIndex - (SLICE_COUNT - 1) / 2) * state.separation;
    });
    stackGroup.rotation.set(-0.35, 0.55 + Math.sin(frame.seconds * 0.2) * 0.1, 0);
    noduleGroup.rotation.copy(stackGroup.rotation);
    frame.stackRotation.copy(stackGroup.rotation);

    setGroupOpacity(stackGroup, state.stack);
    setGroupOpacity(noduleGroup, state.nodule);
    noduleSphere.scale.setScalar(1 + 0.15 * Math.sin(frame.seconds * 3));
    frame.noduleWorldPosition.copy(noduleLocalPosition).applyEuler(stackGroup.rotation);
  }

  return { group, update };
}
