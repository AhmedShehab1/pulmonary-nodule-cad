import * as THREE from 'three';

const VERTEX = `
out vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const wrap = (values) => Object.fromEntries(Object.entries(values).map(([key, value]) => [key, { value }]));

/** Full-screen shader passes that share one triangle. */
export function createPasses(renderer) {
  const scene = new THREE.Scene();
  const camera = new THREE.Camera();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  const triangle = new THREE.Mesh(geometry);
  triangle.frustumCulled = false;
  scene.add(triangle);

  function pass(fragmentShader, uniforms) {
    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: `precision highp float;\nprecision highp sampler3D;\nin vec2 vUv;\n${fragmentShader}`,
      uniforms: wrap(uniforms),
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
    });
    return {
      u: material.uniforms,
      render(target) {
        triangle.material = material;
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
      },
    };
  }

  // Two sets are on screen at most (during a transition), so all sets share two groups of targets.
  const slots = [0, 1].map(() => ({ mesh: createTarget({ depth: true }), distance: createTarget() }));
  const resizeSlots = (width, height) => slots.forEach((slot) => Object.values(slot).forEach((target) => resizeTarget(target, width, height)));
  return { pass, slots, resizeSlots };
}

/** Half-float render target; `count` colour outputs, optional readable depth. */
export function createTarget({ count = 1, depth = false } = {}) {
  const target = new THREE.WebGLRenderTarget(4, 4, {
    count,
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: depth,
    samples: depth ? 4 : 0, // smooth edges wherever real geometry is drawn
    generateMipmaps: false,
  });
  if (depth) {
    target.depthTexture = new THREE.DepthTexture(4, 4, THREE.FloatType);
  }
  return target;
}

/**
 * Resizes a target together with its depth. A pass may read the depth before anything is drawn
 * into the target again; three.js would then create it at the old size and the target could no
 * longer be drawn into.
 */
export function resizeTarget(target, width, height) {
  target.setSize(width, height);
  if (target.depthTexture) {
    Object.assign(target.depthTexture.image, { width, height });
  }
}

function readPixels(image) {
  const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, image.width, image.height).data;
}

/** Copies tiles of an atlas image into a 3D texture, keeping its first `channels` colours. */
export function volumeFromAtlas(image, { shape_irc: [depth, rows, cols], columns }, channels) {
  const pixels = readPixels(image);
  const stride = channels === 3 ? 4 : channels; // three-channel 3D textures are stored as RGBA
  const data = new Uint8Array(depth * rows * cols * stride);
  for (let i = 0; i < depth * rows * cols; i++) {
    const [k, r, c] = [Math.floor(i / (rows * cols)), Math.floor(i / cols) % rows, i % cols];
    const x = (k % columns) * cols + c;
    const y = Math.floor(k / columns) * rows + r;
    for (let v = 0; v < channels; v++) {
      data[i * stride + v] = pixels[(y * image.width + x) * 4 + v];
    }
  }
  return texture3d(data, [cols, rows, depth], stride);
}

export function texture3d(data, [width, height, depth], stride) {
  const texture = new THREE.Data3DTexture(data, width, height, depth);
  texture.format = { 1: THREE.RedFormat, 2: THREE.RGFormat, 4: THREE.RGBAFormat }[stride];
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

/** 16-bit values stored in the red and green bytes of a PNG, as a smooth float texture. */
export function floatTextureFromImage(image, [low, high]) {
  const pixels = readPixels(image);
  const data = new Uint16Array(image.width * image.height);
  for (let i = 0; i < data.length; i++) {
    const code = pixels[i * 4] * 256 + pixels[i * 4 + 1];
    data[i] = THREE.DataUtils.toHalfFloat(low + (code / 65535) * (high - low));
  }
  const texture = new THREE.DataTexture(data, image.width, image.height, THREE.RedFormat, THREE.HalfFloatType);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

export function imageTexture(image, { srgb = true, mipmaps = true } = {}) {
  const texture = new THREE.Texture(image);
  texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  texture.generateMipmaps = mipmaps;
  texture.minFilter = mipmaps ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}
