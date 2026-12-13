import * as THREE from 'three';
import { ADDITIVE_BLENDING, makeMaterial } from '../../../presentation/shared/materials.js';

export const MAX_PROJECTION_BLENDING = Object.freeze({
  blending: THREE.CustomBlending,
  blendEquation: THREE.MaxEquation,
  blendSrc: THREE.SrcAlphaFactor,
  blendDst: THREE.OneFactor,
});

/**
 * Builds a dashed circular ring in the XY plane using `LineSegments`.
 * Redundant non-color cue for missed nodules and ceiling thresholds.
 */
export function createDashedRing({
  radius,
  segments = 24,
  color,
  baseOpacity = 0.7,
  dashRatio = 0.55,
  additive = true,
}) {
  const vertices = [];
  const step = (Math.PI * 2) / segments;
  for (let idx = 0; idx < segments; idx++) {
    const a0 = idx * step;
    const a1 = a0 + step * dashRatio;
    vertices.push(
      Math.cos(a0) * radius, Math.sin(a0) * radius, 0,
      Math.cos(a1) * radius, Math.sin(a1) * radius, 0,
    );
  }
  const geometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  const blending = additive ? ADDITIVE_BLENDING : {};
  return new THREE.LineSegments(
    geometry,
    makeMaterial(THREE.LineBasicMaterial, { color, ...blending }, baseOpacity),
  );
}

/**
 * Builds 4 corner L-brackets framing a square region (redundant pipeline/model cue).
 */
export function createCornerBrackets({ halfSize, armLength, color, baseOpacity = 0.9 }) {
  const s = halfSize;
  const a = armLength;
  const corners = [
    [-s, s, 1, -1],
    [s, s, -1, -1],
    [-s, -s, 1, 1],
    [s, -s, -1, 1],
  ];
  const vertices = [];
  for (const [cx, cy, dx, dy] of corners) {
    vertices.push(cx, cy, 0, cx + dx * a, cy, 0);
    vertices.push(cx, cy, 0, cx, cy + dy * a, 0);
  }
  const geometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  return new THREE.LineSegments(
    geometry,
    makeMaterial(THREE.LineBasicMaterial, { color, ...ADDITIVE_BLENDING }, baseOpacity),
  );
}

/**
 * Builds a dashed 3D polyline along an array of `THREE.Vector3` points.
 */
export function createDashedPolyline(points, { color, baseOpacity = 0.85, dashLength = 0.14 }) {
  const vertices = [];
  for (let idx = 0; idx < points.length - 1; idx++) {
    const p0 = points[idx];
    const p1 = points[idx + 1];
    const dist = p0.distanceTo(p1);
    const steps = Math.max(1, Math.floor(dist / (dashLength * 1.85)));
    for (let s = 0; s < steps; s++) {
      const t0 = s / steps;
      const t1 = Math.min(1, t0 + 0.58 / steps);
      const a = new THREE.Vector3().lerpVectors(p0, p1, t0);
      const b = new THREE.Vector3().lerpVectors(p0, p1, t1);
      vertices.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  }
  const geometry = new THREE.BufferGeometry().setAttribute(
    'position',
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  return new THREE.LineSegments(
    geometry,
    makeMaterial(THREE.LineBasicMaterial, { color, ...ADDITIVE_BLENDING }, baseOpacity),
  );
}

/**
 * Builds an 8-slice Maximum Intensity Projection (MIP) plane stack inside a
 * glass tensor cube matching Act I's Beat 06 real-crop rendering.
 */
export function createMipSliceStack(sliceTextures, { width, depth, baseOpacity = 1 }) {
  const stack = new THREE.Group();
  if (!Array.isArray(sliceTextures) || sliceTextures.length === 0) {
    return stack;
  }
  const count = sliceTextures.length;
  const planeGeom = new THREE.PlaneGeometry(width * 0.94, width * 0.94);
  for (let idx = 0; idx < count; idx++) {
    const slice = new THREE.Mesh(
      planeGeom,
      makeMaterial(
        THREE.MeshBasicMaterial,
        { map: sliceTextures[idx], side: THREE.DoubleSide, ...MAX_PROJECTION_BLENDING },
        baseOpacity,
      ),
    );
    slice.position.z = (idx - (count - 1) / 2) * ((depth * 0.9) / Math.max(1, count - 1));
    slice.renderOrder = 1;
    stack.add(slice);
  }
  return stack;
}
