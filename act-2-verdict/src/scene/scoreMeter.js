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
  createCanvas,
  createCanvasTexture,
  createEdges,
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';
import { createDashedPolyline } from './shapes.js';

const METER_X = 1.8;
const METER_BOTTOM = -0.3;
const METER_HEIGHT = 2.15;
const METER_WIDTH = 0.42;

function scoreToY(score) {
  const clamped = Math.max(0, Math.min(1, score));
  return METER_BOTTOM + clamped * METER_HEIGHT;
}

function createDynamicReadout() {
  const canvas = createCanvas(440, 104);
  const ctx = canvas.getContext('2d');
  const texture = createCanvasTexture(canvas);
  const sprite = new THREE.Sprite(
    makeMaterial(THREE.SpriteMaterial, { map: texture, ...ADDITIVE_BLENDING }, 0.98),
  );
  sprite.scale.set(2.35, 0.56, 1);

  let lastKey = '';
  function setText(text, colorHex) {
    const key = `${text}|${colorHex}`;
    if (key === lastKey) {
      return;
    }
    lastKey = key;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '500 32px "JetBrains Mono", monospace';
    ctx.fillStyle = colorHex;
    ctx.textAlign = 'left';
    ctx.fillText(text, 12, 61);
    texture.needsUpdate = true;
    sprite.userData.label = text;
    const textWidth = ctx.measureText(text).width;
    sprite.userData.glyphInsetX = { left: 12 / canvas.width, right: 1 - (12 + textWidth) / canvas.width };
  }

  return { sprite, setText };
}

function createMeterShell(threshold) {
  const shell = new THREE.Group();
  const centerY = METER_BOTTOM + METER_HEIGHT / 2;
  const dims = [METER_WIDTH, METER_HEIGHT, 0.24];

  const glass = createGlassBox(dims, CYAN, 0.08);
  glass.position.set(METER_X, centerY, 0);
  const edges = createEdges(dims, GREY, 0.62);
  edges.position.set(METER_X, centerY, 0);
  shell.add(glass, edges);

  for (const val of [0, 0.5, 1]) {
    const tick = createLabel(val.toFixed(1), HEX_GREY, 1.5);
    tick.position.set(METER_X - 0.46, scoreToY(val), 0);
    shell.add(tick);
  }

  const threshY = scoreToY(threshold);
  const threshBar = new THREE.Mesh(
    new THREE.BoxGeometry(METER_WIDTH + 0.34, 0.026, 0.28),
    makeMaterial(THREE.MeshStandardMaterial, { color: AMBER, emissive: AMBER, emissiveIntensity: 1.35 }, 0.95),
  );
  threshBar.position.set(METER_X, threshY, 0.04);

  const guide = createDashedPolyline(
    [new THREE.Vector3(-0.08, threshY, 0), new THREE.Vector3(METER_X - 0.36, threshY, 0)],
    { color: AMBER, baseOpacity: 0.46, dashLength: 0.1 },
  );
  const threshLabel = createLabel(`threshold ${threshold.toFixed(3)}`, HEX_AMBER, 2.25);
  threshLabel.position.set(METER_X + 1.38, threshY - 0.04, 0);

  shell.add(threshBar, guide, threshLabel);
  return shell;
}

/**
 * Beats 07 & 08 vertical score gauge comparing each held-out nodule score
 * against the validation-fixed threshold (`FOUND` above, `MISSED` below).
 */
export function createScoreMeter({ verdictMetrics }) {
  const group = new THREE.Group();
  if (!verdictMetrics.available) {
    const missing = createLabel('score meter: data missing', HEX_AMBER, 2.8);
    missing.position.set(METER_X, METER_BOTTOM + METER_HEIGHT / 2, 0);
    group.add(missing);
    return {
      group,
      update: (state) => setGroupOpacity(group, state.meter),
    };
  }

  const { threshold } = verdictMetrics;
  const shell = createMeterShell(threshold);
  const fillMaterial = makeMaterial(
    THREE.MeshStandardMaterial,
    { color: CYAN, emissive: CYAN, emissiveIntensity: 1.9, roughness: 0.25 },
    0.9,
  );
  const fillBar = new THREE.Mesh(
    new THREE.BoxGeometry(METER_WIDTH * 0.72, 1, 0.14),
    fillMaterial,
  );
  const readout = createDynamicReadout();
  group.add(shell, fillBar, readout.sprite);

  const foundColor = new THREE.Color(AMBER);
  const missedColor = new THREE.Color(CYAN);

  function update(state) {
    setGroupOpacity(group, state.meter);
    if (state.meter <= 0.005) {
      return;
    }

    const score = Math.max(0.002, Math.min(1, state.meterScore));
    const barHeight = score * METER_HEIGHT;
    const isAbove = score > threshold;

    fillBar.scale.set(1, barHeight, 1);
    fillBar.position.set(METER_X, METER_BOTTOM + barHeight / 2, 0);

    const activeColor = isAbove ? foundColor : missedColor;
    fillMaterial.color.copy(activeColor);
    fillMaterial.emissive.copy(activeColor);
    fillMaterial.emissiveIntensity = isAbove ? 1.25 : 1.05;

    const tagY = isAbove ? METER_BOTTOM + METER_HEIGHT + 0.16 : scoreToY(score);
    readout.sprite.position.set(METER_X + 1.5, tagY, 0);
    readout.setText(
      `score ${score.toFixed(3)} · ${isAbove ? 'FOUND' : 'MISSED'}`,
      isAbove ? HEX_AMBER : HEX_CYAN,
    );
  }

  return { group, update };
}
