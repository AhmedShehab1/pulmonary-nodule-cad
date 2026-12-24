import * as THREE from 'three';

const VERTEX = `
attribute vec4 aTile;
attribute vec4 aLight;   // rgb backlight, w ring
varying vec2 vTile, vLocal;
varying vec4 vLight;
varying float vUp;
void main() {
  vLocal = uv;
  vTile = aTile.xy + uv * aTile.zw;
  vLight = aLight;
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vUp = world.y;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

const FRAGMENT = `
uniform sampler2D uMap;
uniform float uMirror, uFade;
uniform vec3 uRing;
varying vec2 vTile, vLocal;
varying vec4 vLight;
varying float vUp;
void main() {
  vec2 q = abs(vLocal - 0.5) * 2.0;
  float side = max(q.x, q.y);
  float inside = 1.0 - smoothstep(0.88, 0.90, side);
  float seen = texture2D(uMap, vTile, uMirror * 1.5).r;
  float film = seen * seen * 1.6 + 0.035;
  vec3 c = inside * (vLight.rgb * film + vec3(0.010, 0.013, 0.016) * (0.3 + seen));
  c += vLight.rgb * 0.10 * smoothstep(0.90, 0.92, side) * (1.0 - smoothstep(0.94, 1.0, side));
  c += (1.0 - inside) * vec3(0.004, 0.005, 0.006);
  float r = length(vLocal - 0.5) * 2.0;
  float w = 0.035 + fwidth(r) * 0.5;
  c += uRing * vLight.w * (1.0 - smoothstep(w, w * 1.7, abs(r - 0.56)));
  if (uMirror > 0.5) c *= 0.30 * exp(-abs(vUp) * uFade);
  gl_FragColor = vec4(c, 1.0);
}
`;

/**
 * Many small light boxes, each with its own film, brightness and optional amber ring, plus
 * their reflection in a dark polished floor at y = 0.
 */
export function createLightboxes({ map, tiles, columns, rows, fade = 0.55 }) {
  const count = tiles.length;
  const geometry = new THREE.PlaneGeometry(1, 1);
  const uv = new Float32Array(count * 4);
  tiles.forEach((n, i) => uv.set([(n % columns) / columns, 1 - (Math.floor(n / columns) + 1) / rows, 1 / columns, 1 / rows], i * 4));
  geometry.setAttribute('aTile', new THREE.InstancedBufferAttribute(uv, 4));
  const light = new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4);
  geometry.setAttribute('aLight', light);
  const make = (mirror) => new THREE.InstancedMesh(geometry, new THREE.ShaderMaterial({
    vertexShader: VERTEX, fragmentShader: FRAGMENT, side: THREE.DoubleSide,
    uniforms: { uMap: { value: map }, uMirror: { value: mirror }, uFade: { value: fade }, uRing: { value: [2.6, 1.15, 0.16] } },
  }), count);
  const boxes = make(0);
  const mirror = make(1);
  mirror.instanceMatrix = boxes.instanceMatrix;
  mirror.scale.y = -1;
  const group = new THREE.Group();
  group.add(boxes, mirror);
  [boxes, mirror].forEach((mesh) => { mesh.frustumCulled = false; });
  const pose = new THREE.Object3D();

  /** `place(object, i)` sets the transform and returns `[red, green, blue, ring]`. */
  function update(place) {
    for (let i = 0; i < count; i++) {
      pose.position.set(0, 0, 0);
      pose.rotation.set(0, 0, 0);
      pose.scale.setScalar(1);
      light.array.set(place(pose, i), i * 4);
      pose.updateMatrix();
      boxes.setMatrixAt(i, pose.matrix);
    }
    boxes.instanceMatrix.needsUpdate = true;
    light.needsUpdate = true;
  }
  return { group, update };
}

/** Repeatable random numbers. */
export function randomOrder(count, seed) {
  let a = seed;
  return Array.from({ length: count }, () => {
    a = (a * 16807) % 2147483647;
    return a / 2147483647;
  });
}
