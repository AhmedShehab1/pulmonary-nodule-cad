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
  createEdges,
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { createDashedPolyline } from './shapes.js';

const BASE_Y = -0.15;
const MAX_BAR_HEIGHT = 1.85;

function createBarPillar({ x, ratio, width, color, hexColor, valueText, subText, highlight }) {
  const pillar = new THREE.Group();
  const height = Math.max(0.25, ratio * MAX_BAR_HEIGHT);
  const barY = BASE_Y + height / 2;

  const box = createGlassBox([width, height, 0.36], color, highlight ? 0.38 : 0.18, {
    emissiveIntensity: highlight ? 0.55 : 0.16,
  });
  box.position.set(x, barY, 0);

  const edges = createEdges([width, height, 0.36], color, highlight ? 0.98 : 0.55);
  edges.position.set(x, barY, 0);

  const valLabel = createLabel(valueText, hexColor, 2.05);
  valLabel.position.set(x, BASE_Y + height + 0.22, 0);

  pillar.add(box, edges, valLabel);
  if (subText) {
    const subLabel = createLabel(subText, HEX_GREY, 1.85);
    subLabel.position.set(x, BASE_Y - 0.24, 0);
    pillar.add(subLabel);
  }
  return pillar;
}

function createBaseLine(xStart, xEnd, color) {
  const verts = [xStart, BASE_Y, 0, xEnd, BASE_Y, 0];
  return new THREE.LineSegments(
    new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(verts, 3)),
    makeMaterial(THREE.LineBasicMaterial, { color, ...ADDITIVE_BLENDING }, 0.55),
  );
}

function buildPilotPanel(pilot, aug) {
  const panel = new THREE.Group();
  const header = createLabel(`subset0 · ${pilot.label}`, HEX_AMBER, 3.0);
  header.position.set(-2.65, BASE_Y + MAX_BAR_HEIGHT + 0.55, 0);
  const noiseSubText = aug.available ? `+${aug.noiseHu.toFixed(0)} HU noise` : 'noise';

  const noiseBar = createBarPillar({
    x: -3.3,
    ratio: pilot.noiseFound / pilot.total,
    width: 0.72,
    color: AMBER,
    hexColor: HEX_AMBER,
    valueText: `${pilot.noiseFound}/${pilot.total}`,
    subText: noiseSubText,
    highlight: true,
  });
  const noNoiseBar = createBarPillar({
    x: -2.0,
    ratio: pilot.noNoiseFound / pilot.total,
    width: 0.72,
    color: GREY,
    hexColor: HEX_GREY,
    valueText: `${pilot.noNoiseFound}/${pilot.total}`,
    subText: 'no noise',
    highlight: false,
  });

  panel.add(header, createBaseLine(-3.95, -1.35, GREY), noiseBar, noNoiseBar);
  return panel;
}

function buildRecordedPanel(aug) {
  const panel = new THREE.Group();
  if (!aug.available) {
    const missing = createLabel('subsets 0–5: data missing', HEX_AMBER, 3.2);
    missing.position.set(2.25, BASE_Y + MAX_BAR_HEIGHT / 2, 0);
    panel.add(missing);
    return panel;
  }

  const header = createLabel(`subsets 0–5 · recorded (${aug.valScans} val scans)`, HEX_CYAN, 3.4);
  header.position.set(2.25, BASE_Y + MAX_BAR_HEIGHT + 0.55, 0);

  const barSpecs = [
    { x: 1.0, found: aug.nonoiseS1, subText: 'no noise s1', highlight: true },
    { x: 1.85, found: aug.nonoiseS2, subText: 'no noise s2', highlight: true },
    { x: 2.85, found: aug.noiseS1, subText: 'noise s1', highlight: false },
    { x: 3.7, found: aug.noiseS2, subText: 'noise s2', highlight: false },
  ];
  const pillars = barSpecs.map(({ x, found, subText, highlight }) =>
    createBarPillar({
      x,
      ratio: found / aug.total,
      width: 0.52,
      color: highlight ? CYAN : GREY,
      hexColor: highlight ? HEX_CYAN : HEX_GREY,
      valueText: `${found}/${aug.total}`,
      subText,
      highlight,
    }),
  );

  panel.add(header, createBaseLine(0.55, 4.15, CYAN), ...pillars);
  return panel;
}

function buildFlipBridge() {
  const bridge = new THREE.Group();
  const risingPts = [
    new THREE.Vector3(-1.35, 1.12, 0),
    new THREE.Vector3(-0.4, 1.28, 0.12),
    new THREE.Vector3(0.55, 1.4, 0),
  ];
  const fallingPts = [
    new THREE.Vector3(-1.35, 1.38, 0),
    new THREE.Vector3(-0.4, 1.2, -0.12),
    new THREE.Vector3(0.55, 1.06, 0),
  ];
  const risingLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(risingPts),
    makeMaterial(THREE.LineBasicMaterial, { color: CYAN, ...ADDITIVE_BLENDING }, 0.9),
  );
  const fallingLine = createDashedPolyline(fallingPts, {
    color: AMBER,
    baseOpacity: 0.72,
    dashLength: 0.12,
  });
  const badge = createLabel('winner flips', HEX_AMBER, 2.05);
  badge.position.set(-0.4, 1.72, 0);
  bridge.add(risingLine, fallingLine, badge);
  return bridge;
}

/**
 * Beat 05 side-by-side comparison contrasting the small `subset0` pilot
 * (explicitly labeled `"pilot, not recorded"`) against the recorded multi-seed
 * `subsets 0–5` validation runs.
 */
export function createPilotFlip({ pilot, augMetrics }) {
  const group = new THREE.Group();
  group.add(buildPilotPanel(pilot, augMetrics), buildRecordedPanel(augMetrics));
  if (augMetrics.available) {
    group.add(buildFlipBridge());
  }

  function update(state) {
    setGroupOpacity(group, state.pilotFlip);
  }

  return { group, update };
}
