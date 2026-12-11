import * as THREE from 'three';
import { setGroupOpacity } from '../../../presentation/shared/materials.js';
import { HU_SLICE_FRAGMENT_SHADER, HU_SLICE_VERTEX_SHADER } from '../shaders/huSlice.js';

/**
 * Builds Beat 04's Hounsfield-unit sweep shader plane that transitions from
 * raw scanner glare to the [-1000, +1000] HU clamped slice.
 */
export function createHuSlice({ rawTexture, clampedTexture }) {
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
  group.add(new THREE.Mesh(new THREE.PlaneGeometry(6, 6), material));

  function update(state) {
    uniforms.sweep.value = state.sweep;
    uniforms.opacity.value = state.slice;
    setGroupOpacity(group, state.slice);
  }

  return { group, update };
}
