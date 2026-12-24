import { createCamera } from './camera.js';

const DISTANCE = `
layout(location = 0) out vec4 o;
uniform sampler2D uDepth;
uniform vec2 uClip;
void main() {
  float z = texture(uDepth, vUv).r;
  o = vec4(uClip.x * uClip.y / (uClip.y - z * (uClip.y - uClip.x)), 1.0, 0.0, 1.0);
}
`;

/** Camera, targets and drawing for sets that are ordinary geometry. */
export function createRoom(gpu) {
  const view = createCamera();
  const distance = gpu.pass(DISTANCE, { uDepth: null, uClip: view.clip });
  let size = { width: 4, height: 4 };

  return {
    view,
    aspect: () => size.width / size.height,
    height: () => size.height,
    resize(width, height) {
      size = { width, height };
    },
    /** Draws `scene` with the camera already updated from `p` into target group `slot`. */
    render(renderer, scene, p, slot) {
      const targets = gpu.slots[slot];
      renderer.setRenderTarget(targets.mesh);
      renderer.setClearColor(0x000000, 1);
      renderer.clear();
      renderer.render(scene, view.camera);
      distance.u.uDepth.value = targets.mesh.depthTexture;
      distance.render(targets.distance);
      return { color: targets.mesh.texture, depth: targets.distance.texture, focus: p.focus > 0 ? p.focus : p.dist };
    },
  };
}

export const CAMERA_DEFAULTS = Object.freeze({
  yaw: 0, pitch: 0, roll: 0, dist: 5, tx: 0, ty: 0, tz: 0, fov: 34, px: 0, py: 0, focus: 0, aperture: 0, fit: 0,
});
