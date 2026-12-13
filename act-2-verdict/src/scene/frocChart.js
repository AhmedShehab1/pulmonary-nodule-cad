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
import { FROC_FP_TICKS } from '../config/constants.js';
import { createCornerBrackets, createDashedPolyline } from './shapes.js';

const LEFT = -3.45;
const RIGHT = 3.45;
const BOTTOM = -0.18;
const TOP = 2.02;
const MIN_RECALL = 0.5;
const MAX_RECALL = 1.0;

function mapFpToX(fpPerScan) {
  const logMin = Math.log2(0.5);
  const logMax = Math.log2(8.0);
  const frac = (Math.log2(Math.max(0.5, fpPerScan)) - logMin) / (logMax - logMin);
  return LEFT + frac * (RIGHT - LEFT);
}

function mapRecallToY(recall) {
  const frac = (Math.max(MIN_RECALL, Math.min(MAX_RECALL, recall)) - MIN_RECALL) / (MAX_RECALL - MIN_RECALL);
  return BOTTOM + frac * (TOP - BOTTOM);
}

function createFrocFrame(cost) {
  const frame = new THREE.Group();
  const axisVerts = [
    LEFT, BOTTOM, 0, RIGHT, BOTTOM, 0,
    LEFT, BOTTOM, 0, LEFT, TOP, 0,
    RIGHT, BOTTOM, 0, RIGHT, TOP, 0,
  ];
  frame.add(
    new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(axisVerts, 3)),
      makeMaterial(THREE.LineBasicMaterial, { color: GREY }, 0.55),
    ),
  );

  for (const tick of FROC_FP_TICKS) {
    const x = mapFpToX(tick);
    const gridVerts = [x, BOTTOM, -0.02, x, TOP, -0.02];
    frame.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(gridVerts, 3)),
        makeMaterial(THREE.LineBasicMaterial, { color: GREY }, 0.22),
      ),
    );
    const label = createLabel(String(tick), HEX_GREY, 1.7);
    label.position.set(x, BOTTOM - 0.22, 0);
    frame.add(label);
  }

  const xTitle = createLabel('false alarms per scan (log scale)', HEX_GREY, 2.55);
  xTitle.position.set(0, BOTTOM - 0.5, 0);

  const valAxisLabel = createLabel(`val / ${cost.valTotal}`, HEX_GREY, 1.95);
  valAxisLabel.position.set(LEFT - 0.56, TOP + 0.18, 0);
  const testAxisLabel = createLabel(`test / ${cost.testTotal}`, HEX_CYAN, 2.05);
  testAxisLabel.position.set(RIGHT + 0.58, TOP + 0.18, 0);

  const ceilY = mapRecallToY(cost.testCeiling / cost.testTotal);
  const ceilLine = createDashedPolyline(
    [new THREE.Vector3(LEFT, ceilY, -0.01), new THREE.Vector3(RIGHT, ceilY, -0.01)],
    { color: GREY, baseOpacity: 0.45, dashLength: 0.14 },
  );
  const ceilTag = createLabel(
    `V2 ceiling (${cost.testCeiling}/${cost.testTotal} test · ${cost.valCeiling}/${cost.valTotal} val)`,
    HEX_GREY,
    2.9,
  );
  ceilTag.position.set(-1.72, ceilY + 0.2, 0);

  frame.add(xTitle, valAxisLabel, testAxisLabel, ceilLine, ceilTag);
  return frame;
}

function createValCurve(cost) {
  const group = new THREE.Group();
  const points = cost.valFroc.map(
    (pt) => new THREE.Vector3(mapFpToX(pt.target_fp_per_scan), mapRecallToY(pt.nodule_recall), -0.04),
  );
  group.add(createDashedPolyline(points, { color: GREY, baseOpacity: 0.85, dashLength: 0.14 }));

  const markerGeom = new THREE.OctahedronGeometry(0.055, 0);
  cost.valFroc.forEach((_, idx) => {
    const marker = new THREE.Mesh(
      markerGeom,
      makeMaterial(THREE.MeshBasicMaterial, { color: GREY, ...ADDITIVE_BLENDING }, 0.9),
    );
    marker.position.copy(points[idx]);
    group.add(marker);
  });

  const endPt = points[points.length - 1];
  const valTag = createLabel(`val: ${cost.valFroc[cost.valFroc.length - 1].nodules_found}/${cost.valTotal}`, HEX_GREY, 1.9);
  valTag.position.set(endPt.x + 0.72, endPt.y - 0.1, 0);
  group.add(valTag);
  return group;
}

function createTestCurve(cost) {
  const group = new THREE.Group();
  const points = cost.testFroc.map(
    (pt) => new THREE.Vector3(mapFpToX(pt.target_fp_per_scan), mapRecallToY(pt.nodule_recall), 0.04),
  );
  const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal', 0.2);
  const tube = new THREE.Mesh(
    new THREE.TubeGeometry(curve, 56, 0.022, 10, false),
    makeMaterial(THREE.MeshStandardMaterial, { color: CYAN, emissive: CYAN, emissiveIntensity: 1.5 }, 0.98),
  );
  group.add(tube);

  cost.testFroc.forEach((pt, idx) => {
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.052, 12, 12),
      makeMaterial(THREE.MeshBasicMaterial, { color: CYAN, ...ADDITIVE_BLENDING }, 0.98),
    );
    dot.position.copy(points[idx]);
    const label = createLabel(`${pt.nodules_found}`, HEX_CYAN, 1.6);
    const labelOffsetX = idx === 3 ? -0.3 : -0.06;
    const labelOffsetY = idx === 3 ? 0.15 : 0.19;
    label.position.set(points[idx].x + labelOffsetX, points[idx].y + labelOffsetY, 0.04);
    group.add(dot, label);
  });
  return group;
}

function createOperatingMarker(cost) {
  const group = new THREE.Group();
  const testX = mapFpToX(cost.testFpPerScan);
  const testY = mapRecallToY(cost.testFound / cost.testTotal);

  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.13, 0.02, 12, 40),
    makeMaterial(THREE.MeshStandardMaterial, { color: AMBER, emissive: AMBER, emissiveIntensity: 1.55 }, 0.98),
  );
  ring.position.set(testX, testY, 0.09);

  const brackets = createCornerBrackets({ halfSize: 0.2, armLength: 0.075, color: CYAN, baseOpacity: 0.95 });
  brackets.position.set(testX, testY, 0.09);

  const dropLine = createDashedPolyline(
    [new THREE.Vector3(testX, BOTTOM, 0.06), new THREE.Vector3(testX, testY - 0.14, 0.06)],
    { color: AMBER, baseOpacity: 0.72, dashLength: 0.1 },
  );

  const tag = createLabel(
    `fixed t=${cost.threshold.toFixed(3)} → ${cost.testFound}/${cost.testTotal} @ ${cost.testFpPerScan.toFixed(2)}`,
    HEX_AMBER,
    3.25,
  );
  tag.position.set(testX - 0.1, TOP + 0.42, 0.1);

  const valX = mapFpToX(cost.valFpPerScan);
  const valY = mapRecallToY(cost.valFound / cost.valTotal);
  const valRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.09, 0.016, 10, 32),
    makeMaterial(THREE.MeshBasicMaterial, { color: AMBER, ...ADDITIVE_BLENDING }, 0.85),
  );
  valRing.position.set(valX, valY, 0.02);

  group.add(ring, brackets, dropLine, tag, valRing);
  return group;
}

/**
 * Beat 06 glowing FROC chart (`x = false alarms / scan`, log scale; `y = nodules
 * found` for validation and held-out test) with highlighted operating-point
 * marker at the validation-fixed threshold.
 */
export function createFrocChart({ costMetrics }) {
  const group = new THREE.Group();
  if (!costMetrics.available) {
    const missing = createLabel('FROC curve: data missing', HEX_AMBER, 3.2);
    missing.position.set(0, (BOTTOM + TOP) / 2, 0);
    group.add(missing);
    return {
      group,
      update: (state) => setGroupOpacity(group, state.froc),
    };
  }

  const frame = createFrocFrame(costMetrics);
  const valCurve = createValCurve(costMetrics);
  const testCurve = createTestCurve(costMetrics);
  const opMarker = createOperatingMarker(costMetrics);
  group.add(frame, valCurve, testCurve, opMarker);

  function update(state) {
    setGroupOpacity(frame, state.froc);
    setGroupOpacity(valCurve, state.froc);
    setGroupOpacity(testCurve, state.frocTest);
    setGroupOpacity(opMarker, state.frocOp);
  }

  return { group, update };
}
