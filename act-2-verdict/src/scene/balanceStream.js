import * as THREE from 'three';
import {
  AMBER,
  CYAN,
  GREY,
  HEX_AMBER,
  HEX_CYAN,
  HEX_GREY,
} from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { SAMPLER_STREAM_COUNT } from '../config/constants.js';
import { createDashedPolyline } from './shapes.js';

const CHART_LEFT = 0.25;
const CHART_RIGHT = 3.95;
const CHART_BOTTOM = -0.05;
const CHART_TOP = 1.95;

function mapEpochPoint(epochIdx, epochCount, recallValue) {
  const fracX = epochCount > 1 ? epochIdx / (epochCount - 1) : 0;
  const x = CHART_LEFT + fracX * (CHART_RIGHT - CHART_LEFT);
  const clamped = Math.max(0, Math.min(1, recallValue));
  const y = CHART_BOTTOM + clamped * (CHART_TOP - CHART_BOTTOM);
  return new THREE.Vector3(x, y, 0);
}

function createQuadStrip(vertexPairs, { color, baseOpacity }) {
  const positions = [];
  const indices = [];
  for (let idx = 0; idx < vertexPairs.length; idx++) {
    const [top, bottom] = vertexPairs[idx];
    positions.push(top[0], top[1], top[2], bottom[0], bottom[1], bottom[2]);
    if (idx < vertexPairs.length - 1) {
      const base = idx * 2;
      indices.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  return new THREE.Mesh(
    geometry,
    makeMaterial(THREE.MeshBasicMaterial, { color, side: THREE.DoubleSide, ...ADDITIVE_BLENDING }, baseOpacity),
  );
}

function createRibbonStrip(points, { color, width = 0.06, baseOpacity = 0.92 }) {
  const half = width / 2;
  const pairs = points.map((pt) => [
    [pt.x, pt.y + half, pt.z],
    [pt.x, pt.y - half, pt.z],
  ]);
  return createQuadStrip(pairs, { color, baseOpacity });
}

function createGapCurtain(upperPoints, lowerPoints) {
  const pairs = upperPoints.map((hi, idx) => {
    const lo = lowerPoints[idx];
    return [
      [hi.x, hi.y, hi.z - 0.02],
      [lo.x, lo.y, lo.z - 0.02],
    ];
  });
  return createQuadStrip(pairs, { color: AMBER, baseOpacity: 0.1 });
}

function createChartAxes(epochCount) {
  const axesGroup = new THREE.Group();
  const axisVerts = [
    CHART_LEFT, CHART_BOTTOM, 0, CHART_RIGHT, CHART_BOTTOM, 0,
    CHART_LEFT, CHART_BOTTOM, 0, CHART_LEFT, CHART_TOP, 0,
  ];
  axesGroup.add(
    new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(axisVerts, 3)),
      makeMaterial(THREE.LineBasicMaterial, { color: GREY }, 0.55),
    ),
  );

  const label100 = createLabel('100%', HEX_GREY, 1.8);
  label100.position.set(CHART_LEFT - 0.42, CHART_TOP, 0);
  const label50 = createLabel('50%', HEX_GREY, 1.8);
  label50.position.set(CHART_LEFT - 0.42, (CHART_BOTTOM + CHART_TOP) / 2, 0);
  const xLabel = createLabel(`epochs 1–${epochCount}`, HEX_GREY, 2.2);
  xLabel.position.set((CHART_LEFT + CHART_RIGHT) / 2, CHART_BOTTOM - 0.28, 0);
  axesGroup.add(label100, label50, xLabel);
  return axesGroup;
}

function createSamplerStream(balanceMetrics) {
  const streamGroup = new THREE.Group();
  const half = SAMPLER_STREAM_COUNT / 2;
  const posMesh = new THREE.InstancedMesh(
    new THREE.TorusGeometry(0.06, 0.015, 8, 20),
    makeMaterial(THREE.MeshStandardMaterial, { color: AMBER, emissive: AMBER, emissiveIntensity: 2 }, 0.95),
    half,
  );
  const negMesh = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.085, 0.085, 0.085),
    makeMaterial(THREE.MeshStandardMaterial, { color: CYAN, emissive: CYAN, emissiveIntensity: 1.8 }, 0.9),
    half,
  );

  const gate = new THREE.Mesh(
    new THREE.TorusGeometry(0.28, 0.018, 10, 40),
    makeMaterial(THREE.MeshStandardMaterial, { color: CYAN, emissive: CYAN, emissiveIntensity: 1.45 }, 0.9),
  );
  gate.position.set(-2.55, 0.12, 0);
  gate.rotation.y = Math.PI / 2;

  const streamText = balanceMetrics.nodulesAvailable
    ? `${balanceMetrics.ratio}:${balanceMetrics.ratio} sampler stream`
    : 'sampler stream · data missing';
  const gateLabel = createLabel(streamText, HEX_CYAN, 2.4);
  gateLabel.position.set(-2.55, -0.38, 0);

  const ringsHeaderText = balanceMetrics.nodulesAvailable
    ? `${balanceMetrics.nodulesFound}/${balanceMetrics.nodulesTotal} nodules @ ≤${balanceMetrics.maxFpPerScan} FP/scan`
    : 'nodules: data missing';
  const ringsHeader = createLabel(ringsHeaderText, HEX_AMBER, 2.85);
  ringsHeader.position.set(-2.45, 2.18, 0);

  streamGroup.add(posMesh, negMesh, gate, gateLabel, ringsHeader);
  return { streamGroup, posMesh, negMesh, half };
}

function updateSamplerParticles(sampler, seconds, reducedMotion) {
  const dummy = new THREE.Object3D();
  const phase = reducedMotion ? 0.35 : seconds * 0.26;
  for (let idx = 0; idx < sampler.half; idx++) {
    const tPos = (phase + idx / sampler.half) % 1;
    const xPos = -4.25 + tPos * 3.4;
    const yPos = tPos < 0.5 ? 0.12 + (1 - tPos * 2) * 0.34 : 0.12;
    dummy.position.set(xPos, yPos, 0);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    sampler.posMesh.setMatrixAt(idx, dummy.matrix);

    const tNeg = (phase + (idx + 0.5) / sampler.half) % 1;
    const xNeg = -4.25 + tNeg * 3.4;
    const yNeg = tNeg < 0.5 ? 0.12 - (1 - tNeg * 2) * 0.34 : 0.12;
    dummy.position.set(xNeg, yNeg, 0);
    dummy.updateMatrix();
    sampler.negMesh.setMatrixAt(idx, dummy.matrix);
  }
  sampler.posMesh.instanceMatrix.needsUpdate = true;
  sampler.negMesh.instanceMatrix.needsUpdate = true;
}

function buildRecallRibbons(balanceMetrics) {
  const ribbonsGroup = new THREE.Group();
  if (!balanceMetrics.curvesAvailable) {
    const missingTag = createLabel('curve recall: data missing', HEX_AMBER, 3.0);
    missingTag.position.set((CHART_LEFT + CHART_RIGHT) / 2, (CHART_BOTTOM + CHART_TOP) / 2, 0);
    ribbonsGroup.add(missingTag);
    return ribbonsGroup;
  }

  const epochs = balanceMetrics.curveEpochs;
  const trainPts = epochs.map((ep, idx) => mapEpochPoint(idx, epochs.length, ep.train.recall));
  const valPts = epochs.map((ep, idx) => mapEpochPoint(idx, epochs.length, ep.val.recall));

  ribbonsGroup.add(
    createChartAxes(epochs.length),
    createGapCurtain(trainPts, valPts),
    createRibbonStrip(trainPts, { color: CYAN, width: 0.065, baseOpacity: 0.95 }),
    createDashedPolyline(valPts, { color: AMBER, baseOpacity: 0.95, dashLength: 0.12 }),
  );

  const nodeGeom = new THREE.SphereGeometry(0.042, 12, 12);
  trainPts.forEach((pt) => {
    const node = new THREE.Mesh(
      nodeGeom,
      makeMaterial(THREE.MeshBasicMaterial, { color: CYAN, ...ADDITIVE_BLENDING }, 0.95),
    );
    node.position.copy(pt);
    ribbonsGroup.add(node);
  });
  valPts.forEach((pt) => {
    const node = new THREE.Mesh(
      new THREE.TorusGeometry(0.045, 0.012, 8, 20),
      makeMaterial(THREE.MeshBasicMaterial, { color: AMBER, ...ADDITIVE_BLENDING }, 0.95),
    );
    node.position.copy(pt);
    ribbonsGroup.add(node);
  });

  const threshSuffix = balanceMetrics.nodulesAvailable ? `per candidate @ ${balanceMetrics.curveThreshold}` : 'per candidate';
  const bestSuffix = balanceMetrics.nodulesAvailable ? `, best E${balanceMetrics.bestEpoch}` : '';
  const lastTrainPct = (balanceMetrics.lastTrainRecall * 100).toFixed(1);
  const bestValPct = (balanceMetrics.bestValRecall * 100).toFixed(1);

  const trainLabel = createLabel(`Train: ${lastTrainPct}% (${threshSuffix})`, HEX_CYAN, 3.35);
  trainLabel.position.set(2.12, CHART_TOP + 0.26, 0);
  const valLabel = createLabel(`Val: ${bestValPct}% (${threshSuffix}${bestSuffix})`, HEX_AMBER, 3.55);
  valLabel.position.set(2.12, valPts[valPts.length - 1].y - 0.36, 0);
  ribbonsGroup.add(trainLabel, valLabel);
  return ribbonsGroup;
}

/**
 * Beat 03 visualization: left 1:1 balanced positive/negative sampler stream
 * paired with right-side per-epoch train vs validation per-candidate recall
 * ribbons read directly from the recorded TensorBoard curve JSON.
 */
export function createBalanceStream({ balanceMetrics }) {
  const group = new THREE.Group();
  const sampler = createSamplerStream(balanceMetrics);
  const ribbonsGroup = buildRecallRibbons(balanceMetrics);
  group.add(sampler.streamGroup, ribbonsGroup);

  function update(state, frame) {
    setGroupOpacity(sampler.streamGroup, state.sampler);
    setGroupOpacity(ribbonsGroup, state.ribbons);
    if (state.sampler > 0.005) {
      updateSamplerParticles(sampler, frame.seconds, frame.reducedMotion);
    }
  }

  return { group, update };
}
