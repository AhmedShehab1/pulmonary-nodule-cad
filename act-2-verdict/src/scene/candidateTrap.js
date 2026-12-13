import * as THREE from 'three';
import { AMBER, CYAN, GREY, HEX_AMBER } from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { TRAP_POINT_COUNT } from '../config/constants.js';
import { createDashedRing } from './shapes.js';

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function createCyanCandidateField() {
  const rng = seededRandom(20261212);
  const geometry = new THREE.OctahedronGeometry(0.03, 0);
  const material = makeMaterial(
    THREE.MeshBasicMaterial,
    { color: CYAN, ...ADDITIVE_BLENDING },
    0.58,
  );
  const mesh = new THREE.InstancedMesh(geometry, material, TRAP_POINT_COUNT);
  const dummy = new THREE.Object3D();

  for (let idx = 0; idx < TRAP_POINT_COUNT; idx++) {
    const theta = rng() * Math.PI * 2;
    const u = rng() * 2 - 1;
    const radius = Math.cbrt(rng());
    const sinPhi = Math.sqrt(1 - u * u);
    dummy.position.set(
      radius * sinPhi * Math.cos(theta) * 4.9,
      radius * u * 1.48 + 0.72,
      radius * sinPhi * Math.sin(theta) * 2.2 - 1.2,
    );
    dummy.scale.setScalar(0.55 + rng() * 0.9);
    dummy.updateMatrix();
    mesh.setMatrixAt(idx, dummy.matrix);
  }
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

function computeRingPosition(index, totalCount) {
  const cols = 11;
  const rows = Math.ceil(totalCount / cols);
  const col = index % cols;
  const row = Math.floor(index / cols);
  const normX = (col - (cols - 1) / 2) / ((cols - 1) / 2);
  const normY = ((rows - 1) / 2 - row) / Math.max(1, (rows - 1) / 2);
  return {
    x: normX * 3.15,
    y: normY * 1.15,
    z: -Math.abs(normX) * 0.45 + 0.35,
  };
}

/**
 * Missed-nodule cue: two concentric dashed rings (reads as a thicker stroke at
 * 1080p) drawn with normal blending above the additive candidate cloud so the
 * amber dashes stay amber instead of washing out to white.
 */
function createMissedRing(color) {
  const ring = new THREE.Group();
  for (const radius of [0.145, 0.151]) {
    const dashes = createDashedRing({
      radius,
      segments: 12,
      color,
      baseOpacity: 0.95,
      dashRatio: 0.5,
      additive: false,
    });
    dashes.renderOrder = 5;
    ring.add(dashes);
  }
  return ring;
}

function createSingleNoduleSlot(index, totalCount, v2Ceiling) {
  const slot = new THREE.Group();
  const pos = computeRingPosition(index, totalCount);
  slot.position.set(pos.x, pos.y, pos.z);

  const isReachable = index < v2Ceiling;
  const solidRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.145, 0.022, 10, 32),
    makeMaterial(
      THREE.MeshStandardMaterial,
      { color: AMBER, emissive: AMBER, emissiveIntensity: 1.45, roughness: 0.3 },
      0.95,
    ),
  );
  const coreDot = new THREE.Mesh(
    new THREE.SphereGeometry(0.038, 10, 10),
    makeMaterial(THREE.MeshBasicMaterial, { color: AMBER, ...ADDITIVE_BLENDING }, 0.9),
  );
  const litGroup = new THREE.Group();
  litGroup.add(solidRing, coreDot);

  const darkRing = createMissedRing(isReachable ? AMBER : GREY);

  slot.add(litGroup, darkRing);
  return { slot, litGroup, darkRing };
}

function populateRingsRoot(ringsRoot, trapMetrics) {
  const slots = [];
  if (!trapMetrics.available) {
    ringsRoot.add(createLabel('nodule counts: data missing', HEX_AMBER, 3.0));
    return slots;
  }
  for (let idx = 0; idx < trapMetrics.nodulesTotal; idx++) {
    const entry = createSingleNoduleSlot(idx, trapMetrics.nodulesTotal, trapMetrics.v2Ceiling);
    ringsRoot.add(entry.slot);
    slots.push(entry);
  }
  return slots;
}

function syncSlotOpacities(slots, ringsRoot, state) {
  if (slots.length === 0) {
    setGroupOpacity(ringsRoot, state.ringsOpacity);
    return;
  }
  const litThreshold = Math.round(state.litRings);
  for (let idx = 0; idx < slots.length; idx++) {
    const isLit = idx < litThreshold;
    setGroupOpacity(slots[idx].litGroup, isLit ? state.ringsOpacity : 0);
    setGroupOpacity(slots[idx].darkRing, isLit ? 0 : state.ringsOpacity);
  }
}

/**
 * Beat 02 accuracy-trap instanced cyan candidate field paired with the
 * validation nodule ring array derived from `eval_val.json` that carries
 * forward into Beats 03 and 04.
 */
export function createCandidateTrap({ trapMetrics }) {
  const group = new THREE.Group();
  const cloud = createCyanCandidateField();
  const ringsRoot = new THREE.Group();
  const slots = populateRingsRoot(ringsRoot, trapMetrics);
  group.add(cloud, ringsRoot);

  function update(state, frame) {
    setGroupOpacity(cloud, state.trapCloud);
    if (!frame.reducedMotion && state.trapCloud > 0.005) {
      cloud.rotation.y = frame.seconds * 0.035;
    }

    ringsRoot.visible = state.ringsOpacity > 0.005;
    ringsRoot.position.set(state.ringsX, state.ringsY, 0);
    ringsRoot.scale.setScalar(state.ringsScale);
    if (ringsRoot.visible) {
      syncSlotOpacities(slots, ringsRoot, state);
    }
  }

  return { group, update };
}
