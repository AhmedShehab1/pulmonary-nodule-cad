import * as THREE from 'three';
import { AMBER, CYAN, HEX_AMBER } from '../../../presentation/shared/constants.js';
import {
  createEdges,
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { CROP_DEPTH, CROP_WIDTH } from '../config/constants.js';
import { createCornerBrackets, createDashedRing, createMipSliceStack } from './shapes.js';

function createSolidVerdictRing() {
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(1.18, 0.032, 16, 72),
    makeMaterial(
      THREE.MeshStandardMaterial,
      {
        color: AMBER,
        emissive: AMBER,
        emissiveIntensity: 1.35,
        metalness: 0.35,
        roughness: 0.3,
      },
      0.95,
    ),
  );
  ring.renderOrder = 4;
  return ring;
}

function createGlassCubeShell() {
  const dimensions = [CROP_WIDTH, CROP_WIDTH, CROP_DEPTH];
  const shell = new THREE.Group();
  const edges = createEdges(dimensions, CYAN, 0.95);
  const glass = createGlassBox(dimensions, CYAN, 0.06);
  edges.renderOrder = 3;
  glass.renderOrder = 3;
  shell.add(edges, glass);
  return shell;
}

function createCropOrMissing(slices) {
  if (slices) {
    return createMipSliceStack(slices, { width: CROP_WIDTH, depth: CROP_DEPTH });
  }
  const missingGroup = new THREE.Group();
  const tag = createLabel('crop image: data missing', HEX_AMBER, 2.2);
  missingGroup.add(tag);
  return missingGroup;
}

/**
 * Hero glass tensor cube displaying either the protagonist MIP crop or the
 * failure-case MIP crop, paired with redundant verdict cues (solid amber ring
 * for found, dashed amber ring for missed, cyan corner brackets for model).
 */
export function createCropCube({ protagonistSlices, failureSlices }) {
  const group = new THREE.Group();
  const cubeBody = new THREE.Group();
  const shell = createGlassCubeShell();
  const protagStack = createCropOrMissing(protagonistSlices);
  const failureStack = createCropOrMissing(failureSlices);
  cubeBody.add(shell, protagStack, failureStack);

  const solidRing = createSolidVerdictRing();
  const dashedRing = createDashedRing({
    radius: 1.18,
    segments: 24,
    color: AMBER,
    baseOpacity: 0.95,
    dashRatio: 0.52,
  });
  dashedRing.renderOrder = 4;

  const brackets = createCornerBrackets({
    halfSize: 1.32,
    armLength: 0.28,
    color: CYAN,
    baseOpacity: 0.9,
  });
  brackets.renderOrder = 4;

  group.add(cubeBody, solidRing, dashedRing, brackets);

  function update(state, frame) {
    const cubeVisibility = Math.max(state.protagCube, state.failureCube);
    group.visible = cubeVisibility > 0.005 || state.solidRing > 0.005 || state.dashedRing > 0.005;
    group.position.set(state.cubeX, state.cubeY, state.cubeZ);
    group.scale.setScalar(state.cubeScale);

    const driftY = frame.reducedMotion ? 0.28 : 0.28 + Math.sin(frame.seconds * 0.45) * 0.22;
    const driftX = frame.reducedMotion ? -0.08 : -0.08 + Math.cos(frame.seconds * 0.35) * 0.07;
    cubeBody.rotation.set(driftX, driftY, 0);

    setGroupOpacity(shell, cubeVisibility);
    setGroupOpacity(protagStack, state.protagCube);
    setGroupOpacity(failureStack, state.failureCube);
    setGroupOpacity(solidRing, state.solidRing);
    setGroupOpacity(dashedRing, state.dashedRing);
    setGroupOpacity(brackets, state.brackets);

    frame.noduleWorldPosition.set(state.cubeX, state.cubeY, state.cubeZ);
  }

  return { group, update };
}
