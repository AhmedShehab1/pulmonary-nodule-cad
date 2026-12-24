import * as THREE from 'three';

const NEAR = 0.02;
const FAR = 60;
const DESIGN_ASPECT = 1.45; // narrower screens open the lens instead of cropping the picture

/**
 * An orbit camera described by plain numbers, so any two positions can be blended.
 * `px`, `py` slide the picture sideways without changing the perspective: text gets its room.
 */
export function createCamera() {
  const camera = new THREE.PerspectiveCamera(40, 1, NEAR, FAR);
  camera.matrixAutoUpdate = false;
  camera.matrixWorldAutoUpdate = false;
  const eye = new THREE.Vector3();
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const up = new THREE.Vector3();
  const basis = new THREE.Matrix3();
  const lens = [1, 1];
  const shift = [0, 0];

  function aim(p) {
    const [cy, sy, cp, sp] = [Math.cos(p.yaw), Math.sin(p.yaw), Math.cos(p.pitch), Math.sin(p.pitch)];
    forward.set(-sy * cp, -sp, -cy * cp);
    right.set(cy, 0, -sy);
    up.crossVectors(right, forward);
    const [cr, sr] = [Math.cos(p.roll), Math.sin(p.roll)];
    const flat = right.clone();
    right.multiplyScalar(cr).addScaledVector(up, sr);
    up.multiplyScalar(cr).addScaledVector(flat, -sr);
    eye.set(p.tx, p.ty, p.tz).addScaledVector(forward, -p.dist);
  }

  function update(p, aspect) {
    aim(p);
    const portrait = aspect < 1;
    // An upright phone cuts the sides a little, unless `fit` asks for the whole width, as for a wall that is counted.
    const open = Math.max(1, DESIGN_ASPECT / aspect);
    const tall = Math.tan((p.fov * Math.PI) / 360) * (portrait ? open * (0.72 + 0.28 * (p.fit || 0)) : open);
    lens[0] = tall * aspect;
    lens[1] = tall;
    shift[0] = portrait ? p.px * 0.15 : p.px;
    shift[1] = portrait ? p.py + 0.2 : p.py;
    basis.set(right.x, up.x, forward.x, right.y, up.y, forward.y, right.z, up.z, forward.z);

    const back = forward.clone().negate();
    camera.matrixWorld.makeBasis(right, up, back).setPosition(eye);
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    camera.projectionMatrix.makePerspective(-lens[0] * NEAR, lens[0] * NEAR, lens[1] * NEAR, -lens[1] * NEAR, NEAR, FAR);
    camera.projectionMatrix.elements[8] = -shift[0];
    camera.projectionMatrix.elements[9] = -shift[1];
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    return camera;
  }

  /** Normalised screen position (0..1, y down) of a world point; `behind` when out of view. */
  function project(point) {
    const d = point.clone().sub(eye);
    const z = d.dot(forward);
    return {
      x: (d.dot(right) / z / lens[0] + shift[0]) * 0.5 + 0.5,
      y: 0.5 - (d.dot(up) / z / lens[1] + shift[1]) * 0.5,
      behind: z < NEAR,
      distance: z,
    };
  }

  return { camera, eye, forward, right, up, basis, lens, shift, clip: [NEAR, FAR], update, project };
}
