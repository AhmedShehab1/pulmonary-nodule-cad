import * as THREE from 'three';
import {
  AMBER,
  CYAN,
  HEX_AMBER,
  HEX_CYAN,
} from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { CROP_STREAM_COUNT } from '../config/constants.js';

function createMonolith() {
  const monolith = new THREE.Group();
  const dimensions = [1.6, 2.4, 1.1];
  monolith.add(
    createEdges(dimensions, AMBER, 1),
    createGlassBox(dimensions, 0x6a4012, 0.4, {
      emissive: AMBER,
      emissiveIntensity: 0.35,
      metalness: 0.5,
    }),
  );
  monolith.position.x = -2.6;
  return monolith;
}

/**
 * Builds Beat 07's two-tier caching visualization: int16 CT monolith,
 * RAM/diskcache ring, and instanced stream of float32 crop cubes.
 */
export function createSpeedup() {
  const group = new THREE.Group();
  const ctMonolith = createMonolith();

  const cacheRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.75, 0.04, 12, 64),
    makeMaterial(THREE.MeshStandardMaterial, {
      color: CYAN,
      emissive: CYAN,
      emissiveIntensity: 2.2,
      metalness: 0.8,
      roughness: 0.25,
    }),
  );
  cacheRing.position.x = 1.2;
  cacheRing.rotation.y = Math.PI / 2;

  const cropStream = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.12, 0.12, 0.12),
    makeMaterial(
      THREE.MeshStandardMaterial,
      {
        color: CYAN,
        emissive: CYAN,
        emissiveIntensity: 2.2,
        metalness: 0.6,
        roughness: 0.2,
      },
      0.95,
    ),
    CROP_STREAM_COUNT,
  );

  const monolithLabel = createLabel('int16 CT · ~2²⁵ values', HEX_AMBER, 3.6);
  const ringLabel = createLabel('lru_cache(maxsize=1) RAM → gzip FanoutCache', HEX_CYAN, 3.8);
  const cropLabel = createLabel('float32 crop · 73,728 (~2¹⁶)', HEX_CYAN, 3);
  monolithLabel.position.set(-2.6, -1.9, 0);
  ringLabel.position.set(1.2, 1.3, 0);
  cropLabel.position.set(3.2, -0.9, 0);

  group.add(ctMonolith, cacheRing, cropStream, monolithLabel, ringLabel, cropLabel);

  const streamDummy = new THREE.Object3D();

  function update(state, frame) {
    setGroupOpacity(group, state.monolith);
    ctMonolith.scale.setScalar(1 + 0.03 * Math.sin(frame.seconds * 2));
    cacheRing.scale.setScalar(1 + 0.06 * Math.sin(frame.seconds * 6));

    for (let cubeIndex = 0; cubeIndex < CROP_STREAM_COUNT; cubeIndex++) {
      const travel = (frame.seconds * 0.7 + cubeIndex / CROP_STREAM_COUNT) % 1;
      streamDummy.position.set(
        1.2 + travel * 3,
        Math.sin(cubeIndex * 2.1) * 0.5 * travel,
        Math.cos(cubeIndex * 1.3) * 0.5 * travel,
      );
      streamDummy.scale.setScalar(1 - 0.3 * travel);
      streamDummy.updateMatrix();
      cropStream.setMatrixAt(cubeIndex, streamDummy.matrix);
    }
    cropStream.instanceMatrix.needsUpdate = true;
  }

  return { group, update };
}
