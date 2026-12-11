import * as THREE from 'three';
import { AMBER, HEX_AMBER } from '../../../presentation/shared/constants.js';
import {
  ADDITIVE_BLENDING,
  createCanvas,
  createCanvasTexture,
  createEdges,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';

const LASER_COUNT = 6;

function createCsvTexture(title, rows) {
  const canvas = createCanvas(512, 320);
  const context = canvas.getContext('2d');
  context.fillStyle = 'rgba(79,216,255,.08)';
  context.fillRect(0, 0, 512, 320);
  context.strokeStyle = 'rgba(79,216,255,.7)';
  context.lineWidth = 3;
  context.strokeRect(2, 2, 508, 316);
  context.fillStyle = '#4fd8ff';
  context.font = 'bold 30px JetBrains Mono, monospace';
  context.fillText(title, 24, 52);
  context.fillStyle = '#d9dce4';
  context.font = '20px JetBrains Mono, monospace';
  rows.forEach((row, rowIndex) => context.fillText(row, 24, 110 + rowIndex * 44));
  return createCanvasTexture(canvas);
}

function createCsvPlane(title, rows) {
  return new THREE.Mesh(
    new THREE.PlaneGeometry(3.4, 2.125),
    makeMaterial(THREE.MeshBasicMaterial, { map: createCsvTexture(title, rows) }),
  );
}

/**
 * Builds Beat 03's paired CSV planes, connecting match lasers, bounding box,
 * and `CandidateInfoTuple` label.
 */
export function createCsvStitch() {
  const group = new THREE.Group();
  const candidatesPlane = createCsvPlane('candidates_V2.csv', [
    'seriesuid',
    'coordX  coordY  coordZ',
    'class (1 positive, 0 not)',
    '754,975 rows (V2)',
  ]);
  const annotationsPlane = createCsvPlane('annotations.csv', [
    'seriesuid',
    'coordX  coordY  coordZ',
    'diameter_mm',
    '1,186 annotated nodules',
  ]);

  const laserGeometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array(36), 3),
  );
  const laserPositions = laserGeometry.attributes.position;
  const matchLasers = new THREE.LineSegments(
    laserGeometry,
    makeMaterial(THREE.LineBasicMaterial, { color: AMBER, ...ADDITIVE_BLENDING }),
  );
  const matchBox = createEdges([1.3, 2.1, 0.6], AMBER, 0.9);
  const tupleLabel = createLabel('CandidateInfoTuple · sorted largest → 0.0 mm', HEX_AMBER, 4.6);
  tupleLabel.position.y = -1.7;
  group.add(candidatesPlane, annotationsPlane, matchLasers, matchBox, tupleLabel);

  function update(state) {
    candidatesPlane.position.x = -state.gap;
    annotationsPlane.position.x = state.gap;
    for (let laserIndex = 0; laserIndex < LASER_COUNT; laserIndex++) {
      const posY = 0.6 - laserIndex * 0.24;
      laserPositions.setXYZ(2 * laserIndex, -state.gap + 1.7, posY, 0.01);
      laserPositions.setXYZ(2 * laserIndex + 1, state.gap - 1.7, posY, 0.01);
    }
    laserPositions.needsUpdate = true;

    setGroupOpacity(group, state.csv);
    matchLasers.material.opacity = state.csv * state.lasers;
    matchBox.material.opacity = state.csv * state.lasers * 0.9;
  }

  return { group, update };
}
