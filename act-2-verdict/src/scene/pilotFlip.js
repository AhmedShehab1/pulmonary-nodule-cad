import * as THREE from 'three';
import { CYAN, GREY, HEX_AMBER, HEX_CYAN, HEX_GREY } from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  createEdges,
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { createDashedPolyline } from './shapes.js';

const BASE_Y = -0.15;
const MAX_BAR_HEIGHT = 1.85;
const BAR_DEPTH = 0.36;
const HEADER_Y = BASE_Y + MAX_BAR_HEIGHT + 0.55;
const CONDITION_Y = BASE_Y - 0.24;
const UNIT_Y = BASE_Y - 0.56;
const PILOT_CENTER_X = -2.65;
const RECORDED_CENTER_X = 2.35;
const DIVIDER_X = -0.4;

/**
 * Condition styling shared by both groups: no noise = filled cyan glass,
 * noise = outline only. The pilot and recorded groups use the same encoding so
 * the condition, not the group, decides the look.
 */
const CONDITION_STYLE = Object.freeze({
  noNoise: { fillOpacity: 0.36, emissiveIntensity: 0.45, edgeOpacity: 0.95 },
  noise: { fillOpacity: 0.035, emissiveIntensity: 0.05, edgeOpacity: 0.95 },
});

function createConditionBar({ x, found, total, width, condition, conditionText }) {
  const style = CONDITION_STYLE[condition];
  const bar = new THREE.Group();
  const height = Math.max(0.25, (found / total) * MAX_BAR_HEIGHT);
  const dims = [width, height, BAR_DEPTH];
  const barY = BASE_Y + height / 2;

  const box = createGlassBox(dims, CYAN, style.fillOpacity, { emissiveIntensity: style.emissiveIntensity });
  box.position.set(x, barY, 0);
  const edges = createEdges(dims, CYAN, style.edgeOpacity);
  edges.position.set(x, barY, 0);

  const valueLabel = createLabel(`${found}/${total}`, HEX_CYAN, 2.05);
  valueLabel.position.set(x, BASE_Y + height + 0.22, 0);
  const conditionLabel = createLabel(conditionText, HEX_GREY, 1.85);
  conditionLabel.position.set(x, CONDITION_Y, 0);

  bar.add(box, edges, valueLabel, conditionLabel);
  return bar;
}

function createBaseLine(xStart, xEnd) {
  const verts = [xStart, BASE_Y, 0, xEnd, BASE_Y, 0];
  return new THREE.LineSegments(
    new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(verts, 3)),
    makeMaterial(THREE.LineBasicMaterial, { color: GREY, ...ADDITIVE_BLENDING }, 0.55),
  );
}

function createGroupLabels({ centerX, header, headerColor, unit }) {
  const headerLabel = createLabel(header, headerColor, 3.0);
  headerLabel.position.set(centerX, HEADER_Y, 0);
  const unitLabel = createLabel(unit, HEX_GREY, 2.0);
  unitLabel.position.set(centerX, UNIT_Y, 0);
  return [headerLabel, unitLabel];
}

function buildPilotPanel(pilot) {
  const panel = new THREE.Group();
  const shared = { total: pilot.total, width: 0.72 };
  panel.add(
    ...createGroupLabels({
      centerX: PILOT_CENTER_X,
      header: 'subset0',
      headerColor: HEX_GREY,
      unit: `${pilot.unit} @ t=${pilot.threshold} (${pilot.label})`,
    }),
    createBaseLine(-3.95, -1.35),
    createConditionBar({ ...shared, x: -3.3, found: pilot.noiseFound, condition: 'noise', conditionText: 'noise' }),
    createConditionBar({ ...shared, x: -2.0, found: pilot.noNoiseFound, condition: 'noNoise', conditionText: 'no noise' }),
  );
  return panel;
}

function buildRecordedPanel(aug) {
  const panel = new THREE.Group();
  if (!aug.available) {
    const missing = createLabel('subsets 0–5: data missing', HEX_AMBER, 3.2);
    missing.position.set(RECORDED_CENTER_X, BASE_Y + MAX_BAR_HEIGHT / 2, 0);
    panel.add(missing);
    return panel;
  }

  const barSpecs = [
    { x: 0.95, found: aug.noiseS1, condition: 'noise', conditionText: 'noise s1' },
    { x: 1.8, found: aug.noiseS2, condition: 'noise', conditionText: 'noise s2' },
    { x: 2.9, found: aug.nonoiseS1, condition: 'noNoise', conditionText: 'no noise s1' },
    { x: 3.75, found: aug.nonoiseS2, condition: 'noNoise', conditionText: 'no noise s2' },
  ];
  const bars = barSpecs.map((spec) => createConditionBar({ ...spec, total: aug.total, width: 0.52 }));

  panel.add(
    ...createGroupLabels({
      centerX: RECORDED_CENTER_X,
      header: `subsets 0–5 (${aug.valScans} val scans)`,
      headerColor: HEX_CYAN,
      unit: `nodules @ ≤${aug.maxFpPerScan} false alarms/scan`,
    }),
    createBaseLine(0.5, 4.2),
    ...bars,
  );
  return panel;
}

function createGroupDivider() {
  return createDashedPolyline(
    [new THREE.Vector3(DIVIDER_X, UNIT_Y - 0.1, 0), new THREE.Vector3(DIVIDER_X, HEADER_Y + 0.1, 0)],
    { color: GREY, baseOpacity: 0.4, dashLength: 0.1 },
  );
}

/**
 * Beat 05 side-by-side comparison of the small `subset0` pilot (explicitly
 * labeled `"pilot, not recorded"`, positive candidates at t=0.5) and the
 * recorded multi-seed `subsets 0–5` validation runs (nodules at the ≤4 false
 * alarms/scan threshold). Each group carries its own unit label and baseline,
 * split by a divider, so the two are never read on a shared scale.
 */
export function createPilotFlip({ pilot, augMetrics }) {
  const group = new THREE.Group();
  group.add(buildPilotPanel(pilot), createGroupDivider(), buildRecordedPanel(augMetrics));

  function update(state) {
    setGroupOpacity(group, state.pilotFlip);
  }

  return { group, update };
}
