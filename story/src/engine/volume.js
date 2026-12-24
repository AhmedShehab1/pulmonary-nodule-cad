import * as THREE from 'three';

/**
 * Ray-marched view of the real CT volume.
 *
 * Volume axes follow the scan: x = column, y = row, z = slice index. On screen the patient
 * stands upright, so slice index points up and rows point away from the viewer (LUNA16 rows
 * run front to back).
 */

const VERTEX = `
void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const FRAGMENT = `
precision highp float;
precision highp sampler3D;
uniform sampler3D uVolume;
uniform vec3 uSize;        // half extent of the box, world units
uniform vec3 uTexel;
uniform vec3 uEye;
uniform mat3 uBasis;       // camera right, up, forward
uniform vec4 uView;        // centre x, centre y (pixels), focal length (pixels), unused
uniform float uVessels, uHaze, uBones, uSlice, uSliceAlpha, uCut, uFocus, uFade;
uniform vec3 uFocusAt;
out vec4 outColor;

float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 toTex(vec3 p) { vec3 q = p / uSize * 0.5 + 0.5; return vec3(q.x, 1.0 - q.z, q.y); }

vec3 normalAt(vec3 c) {
  vec3 e = uTexel * 1.2;
  return vec3(
    texture(uVolume, c + vec3(e.x, 0, 0)).r - texture(uVolume, c - vec3(e.x, 0, 0)).r,
    texture(uVolume, c + vec3(0, 0, e.z)).r - texture(uVolume, c - vec3(0, 0, e.z)).r,
    texture(uVolume, c - vec3(0, e.y, 0)).r - texture(uVolume, c + vec3(0, e.y, 0)).r);
}

void main() {
  vec2 px = (gl_FragCoord.xy - uView.xy) / uView.z;
  vec3 dir = normalize(uBasis * vec3(px, 1.0));
  vec3 inv = 1.0 / dir;
  vec3 a = (-uSize - uEye) * inv, b = (uSize - uEye) * inv;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(lo.x, lo.y), max(lo.z, 0.0)), t1 = min(min(hi.x, hi.y), hi.z);
  vec3 color = vec3(0.0);
  float alpha = 0.0;
  if (t1 > t0) {
    const int STEPS = 230;
    float dt = 2.0 * length(uSize) / float(STEPS);
    float t = t0 + dt * hash(gl_FragCoord.xy);
    float planeY = (uSlice * 2.0 - 1.0) * uSize.y;
    float tPlane = (planeY - uEye.y) * inv.y;
    bool planeDone = uSliceAlpha < 0.01 || tPlane < t0 || tPlane > t1;
    vec3 light = normalize(uBasis * vec3(-0.45, 0.75, -0.75));
    for (int i = 0; i < STEPS; i++) {
      if (t > t1 || alpha > 0.985) break;
      if (!planeDone && t >= tPlane) {
        vec2 s = texture(uVolume, toTex(uEye + dir * tPlane)).rg;
        float shown = clamp((s.r - 0.02) / 0.68, 0.0, 1.0);
        float body = smoothstep(0.16, 0.3, s.r) + s.g * 0.9;
        float w = clamp(body, 0.0, 1.0) * uSliceAlpha * (1.0 - alpha);
        color += w * vec3(shown * 0.92 + 0.02);
        alpha += w;
        planeDone = true;
      }
      vec3 p = uEye + dir * t;
      vec3 c = toTex(p);
      vec2 s = texture(uVolume, c).rg;
      float above = uCut * step(planeY, p.y);
      float vessel = s.g * smoothstep(0.17, 0.40, s.r);
      float bone = (1.0 - s.g) * smoothstep(0.76, 0.98, s.r) * uBones;
      float haze = s.g * uHaze * 0.0075;
      float near = 1.0 - uFocus * smoothstep(0.10, 0.42, distance(p, uFocusAt));
      float density = (vessel * uVessels * 0.55 * near + bone * 0.25) * (1.0 - above) + haze * (1.0 - above);
      if (density > 0.002) {
        vec3 g = normalAt(c);
        float m = length(g);
        float lit = m > 0.004 ? 0.50 + 1.05 * max(dot(-g / m, light), 0.0) : 0.8;
        float depth = 1.0 - 0.55 * smoothstep(0.0, 2.2 * uSize.x, t - t0);
        vec3 tone = mix(vec3(0.50, 0.60, 0.70), vec3(0.98, 0.94, 0.88), smoothstep(0.2, 0.6, s.r)) * lit * depth;
        tone = mix(tone, vec3(0.62, 0.60, 0.56) * lit * depth, clamp(bone * 2.0, 0.0, 1.0));
        float w = clamp(density, 0.0, 1.0) * (1.0 - alpha);
        color += w * tone;
        alpha += w;
      }
      t += dt;
    }
  }
  outColor = vec4(color * uFade, 1.0);
}
`;

function decodeChannel(image, meta) {
  const [depth, rows, cols] = meta.shape_irc;
  const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, image.width, image.height).data;
  const out = new Uint8Array(depth * rows * cols);
  for (let k = 0; k < depth; k++) {
    const x0 = (k % meta.columns) * cols;
    const y0 = Math.floor(k / meta.columns) * rows;
    for (let r = 0; r < rows; r++) {
      let src = ((y0 + r) * image.width + x0) * 4;
      let dst = (k * rows + r) * cols;
      for (let c = 0; c < cols; c++, src += 4) {
        out[dst++] = pixels[src];
      }
    }
  }
  return out;
}

function createVolumeTexture(huImage, lungImage, meta) {
  const [depth, rows, cols] = meta.shape_irc;
  const hu = decodeChannel(huImage, meta);
  const lung = decodeChannel(lungImage, meta);
  const data = new Uint8Array(hu.length * 2);
  for (let i = 0; i < hu.length; i++) {
    data[2 * i] = hu[i];
    data[2 * i + 1] = lung[i];
  }
  const texture = new THREE.Data3DTexture(data, cols, rows, depth);
  texture.format = THREE.RGFormat;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

/** Camera basis for an orbit of `yaw`, `pitch` (radians) at `distance` around `target`. */
function orbit(state) {
  const { yaw, pitch, distance } = state;
  const forward = new THREE.Vector3(
    Math.sin(yaw) * Math.cos(pitch),
    -Math.sin(pitch),
    -Math.cos(yaw) * Math.cos(pitch),
  );
  const right = new THREE.Vector3(Math.cos(yaw), 0, Math.sin(yaw));
  const up = new THREE.Vector3().crossVectors(right, forward);
  const target = new THREE.Vector3(state.tx, state.ty, state.tz);
  return { forward, right, up, eye: target.clone().addScaledVector(forward, -distance) };
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {{ volumeHu: HTMLImageElement, volumeLung: HTMLImageElement }} images
 * @param {object} scan - `scan.json`
 */
export function createVolumeView(canvas, images, scan) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const [slices, rows, cols] = scan.shape_irc;
  const [sx, sy, sz] = scan.spacing_xyz_mm;
  const extent = [cols * sx, slices * sz, rows * sy];
  const scale = 2 / extent[0];
  const size = new THREE.Vector3(...extent.map((mm) => (mm * scale) / 2));
  const [depth, texRows, texCols] = scan.volume.shape_irc;

  const uniforms = {
    uVolume: { value: createVolumeTexture(images.volumeHu, images.volumeLung, scan.volume) },
    uSize: { value: size },
    uTexel: { value: new THREE.Vector3(1 / texCols, 1 / texRows, 1 / depth) },
    uEye: { value: new THREE.Vector3() },
    uBasis: { value: new THREE.Matrix3() },
    uView: { value: new THREE.Vector4() },
    uFocusAt: { value: new THREE.Vector3() },
  };
  const channels = ['Vessels', 'Haze', 'Bones', 'Slice', 'SliceAlpha', 'Cut', 'Focus', 'Fade'];
  channels.forEach((name) => {
    uniforms[`u${name}`] = { value: 0 };
  });

  const scene = new THREE.Scene();
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    uniforms,
    depthTest: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  scene.add(quad);
  const camera = new THREE.Camera();
  let view = { width: 1, height: 1, ratio: 1 };
  let lens = null;

  /** World position of a voxel coordinate `[index, row, col]`. */
  function voxelToWorld([index, row, col]) {
    return new THREE.Vector3(
      ((col / cols) * 2 - 1) * size.x,
      ((index / slices) * 2 - 1) * size.y,
      (1 - (row / rows) * 2) * size.z,
    );
  }

  function resize(width, height) {
    view = { width, height, ratio: Math.min(window.devicePixelRatio, 1.25) };
    renderer.setPixelRatio(view.ratio);
    renderer.setSize(width, height, false);
  }

  /** @param {{cx: number, cy: number, focal: number}} frame - optical centre and focal length, CSS pixels */
  function render(state, frame) {
    const cam = orbit(state);
    lens = { ...cam, ...frame };
    canvas.style.visibility = state.fade > 0.004 ? 'visible' : 'hidden';
    if (state.fade <= 0.004) {
      return;
    }
    uniforms.uEye.value.copy(cam.eye);
    uniforms.uBasis.value.set(
      cam.right.x, cam.up.x, cam.forward.x,
      cam.right.y, cam.up.y, cam.forward.y,
      cam.right.z, cam.up.z, cam.forward.z,
    );
    uniforms.uView.value.set(
      frame.cx * view.ratio, (view.height - frame.cy) * view.ratio, frame.focal * view.ratio, 0,
    );
    channels.forEach((name) => {
      uniforms[`u${name}`].value = state[name[0].toLowerCase() + name.slice(1)];
    });
    uniforms.uFocusAt.value.set(state.tx, state.ty, state.tz);
    renderer.render(scene, camera);
  }

  /** Screen position (CSS pixels) and pixels per millimetre at a voxel coordinate. */
  function project(irc) {
    const rel = voxelToWorld(irc).sub(lens.eye);
    const depthAlong = rel.dot(lens.forward);
    const k = lens.focal / Math.max(depthAlong, 0.01);
    return {
      x: lens.cx + rel.dot(lens.right) * k,
      y: lens.cy - rel.dot(lens.up) * k,
      depth: depthAlong,
      pxPerMm: k * scale,
    };
  }

  return { resize, render, project, voxelToWorld };
}
