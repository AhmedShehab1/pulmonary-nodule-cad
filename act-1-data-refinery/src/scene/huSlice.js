import * as THREE from 'three';
import { AMBER } from '../../../presentation/shared/constants.js';
import { ADDITIVE_BLENDING, makeMaterial, setGroupOpacity } from '../../../presentation/shared/materials.js';
import { HU_SLICE_FRAGMENT_SHADER, HU_SLICE_VERTEX_SHADER } from '../shaders/huSlice.js';

const SLICE_WORLD_SIZE = 6;

function createProtagonistRing(realNodule) {
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.15, 0.18, 48),
    makeMaterial(
      THREE.MeshBasicMaterial,
      { color: AMBER, side: THREE.DoubleSide, ...ADDITIVE_BLENDING },
      0.9,
    ),
  );
  ring.position.set(
    ((realNodule.pixelX + 0.5) / realNodule.width - 0.5) * SLICE_WORLD_SIZE,
    (0.5 - (realNodule.pixelY + 0.5) / realNodule.height) * SLICE_WORLD_SIZE,
    0.01,
  );
  return ring;
}

/**
 * Builds Beat 04's Hounsfield-unit sweep shader plane that transitions from
 * raw scanner range to the [-1000, +1000] HU clipped slice.
 */
export function createHuSlice({ rawTexture, clampedTexture, realNodule = null }) {
  const group = new THREE.Group();
  const uniforms = {
    rawMap: { value: rawTexture },
    clampedMap: { value: clampedTexture },
    sweep: { value: 0 },
    opacity: { value: 0 },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    vertexShader: HU_SLICE_VERTEX_SHADER,
    fragmentShader: HU_SLICE_FRAGMENT_SHADER,
  });
  material.userData.baseOpacity = 1;
  group.add(new THREE.Mesh(new THREE.PlaneGeometry(SLICE_WORLD_SIZE, SLICE_WORLD_SIZE), material));

  const noduleRing = realNodule ? createProtagonistRing(realNodule) : null;
  if (noduleRing) {
    group.add(noduleRing);
  }

  function update(state) {
    uniforms.sweep.value = state.sweep;
    uniforms.opacity.value = state.slice;
    if (noduleRing) {
      noduleRing.material.userData.baseOpacity = 0.35 + 0.65 * state.sweep;
    }
    setGroupOpacity(group, state.slice);
  }

  return { group, update };
}
