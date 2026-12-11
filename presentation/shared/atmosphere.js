import * as THREE from 'three';
import { lerp } from './math.js';

function createShellPoints({ count, minRadius, maxRadius, size, color, opacity, receivesFog }) {
  const positions = new Float32Array(count * 3);
  for (let pointIndex = 0; pointIndex < count; pointIndex++) {
    const direction = new THREE.Vector3().randomDirection();
    direction.multiplyScalar(lerp(minRadius, maxRadius, Math.random())).toArray(positions, pointIndex * 3);
  }
  const geometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.BufferAttribute(positions, 3),
  );
  const material = new THREE.PointsMaterial({
    size,
    color,
    transparent: true,
    opacity,
    fog: receivesFog,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  return new THREE.Points(geometry, material);
}

/**
 * Builds the background starfield and foreground ambient dust layers.
 */
export function createAtmosphere() {
  const group = new THREE.Group();
  const starfield = createShellPoints({
    count: 1800,
    minRadius: 40,
    maxRadius: 90,
    size: 0.18,
    color: 0x9fb4ff,
    opacity: 0.55,
    receivesFog: false,
  });
  const ambientDust = createShellPoints({
    count: 700,
    minRadius: 2,
    maxRadius: 14,
    size: 0.035,
    color: 0x7fdcff,
    opacity: 0.4,
    receivesFog: true,
  });
  group.add(starfield, ambientDust);

  function update(_state, frame) {
    if (frame.reducedMotion) {
      return;
    }
    ambientDust.rotation.y = frame.seconds * 0.01;
    starfield.rotation.y = frame.seconds * 0.004;
  }

  return { group, update };
}
