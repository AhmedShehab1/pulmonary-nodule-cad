import * as THREE from 'three';

export const ADDITIVE_BLENDING = Object.freeze({ blending: THREE.AdditiveBlending });

/**
 * Creates a transparent material initialized to opacity 0 while recording its
 * target peak opacity in `userData.baseOpacity` for `setGroupOpacity`.
 *
 * @param {typeof THREE.Material} MaterialClass
 * @param {object} parameters
 * @param {number} [baseOpacity=1]
 * @returns {THREE.Material}
 */
export function makeMaterial(MaterialClass, parameters, baseOpacity = 1) {
  const material = new MaterialClass({
    transparent: true,
    opacity: 0,
    depthWrite: false,
    ...parameters,
  });
  material.userData.baseOpacity = baseOpacity;
  return material;
}

/**
 * Fades an object hierarchy proportionally to each material's `userData.baseOpacity`
 * and hides the root entirely when nearly invisible to skip unnecessary draw calls.
 *
 * @param {THREE.Object3D} object
 * @param {number} value
 */
export function setGroupOpacity(object, value) {
  object.visible = value > 0.005;
  object.traverse((child) => {
    if (child.material) {
      child.material.opacity = value * child.material.userData.baseOpacity;
    }
  });
}

/**
 * Creates an offscreen HTML canvas with the given pixel dimensions.
 *
 * @param {number} width
 * @param {number} [height=width]
 * @returns {HTMLCanvasElement}
 */
export function createCanvas(width, height = width) {
  return Object.assign(document.createElement('canvas'), { width, height });
}

/**
 * Wraps a canvas in an sRGB Three.js texture with anisotropic filtering.
 *
 * @param {HTMLCanvasElement} canvas
 * @returns {THREE.CanvasTexture}
 */
export function createCanvasTexture(canvas) {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/**
 * Builds additive wireframe edges for an axis-aligned box.
 *
 * @param {[number, number, number]} dimensions - [width, height, depth]
 * @param {number} color
 * @param {number} baseOpacity
 * @returns {THREE.LineSegments}
 */
export function createEdges(dimensions, color, baseOpacity) {
  const [width, height, depth] = dimensions;
  return new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(width, height, depth)),
    makeMaterial(THREE.LineBasicMaterial, { color, ...ADDITIVE_BLENDING }, baseOpacity),
  );
}

/**
 * Builds a translucent clearcoated glass box mesh.
 *
 * @param {[number, number, number]} dimensions - [width, height, depth]
 * @param {number} color
 * @param {number} baseOpacity
 * @param {object} [extra={}]
 * @returns {THREE.Mesh}
 */
export function createGlassBox(dimensions, color, baseOpacity, extra = {}) {
  const [width, height, depth] = dimensions;
  return new THREE.Mesh(
    new THREE.BoxGeometry(width, height, depth),
    makeMaterial(
      THREE.MeshPhysicalMaterial,
      {
        color,
        roughness: 0.35,
        metalness: 0.2,
        clearcoat: 1,
        clearcoatRoughness: 0.2,
        emissive: color,
        emissiveIntensity: 0.25,
        ...extra,
      },
      baseOpacity,
    ),
  );
}

const LABEL_REFERENCE_WIDTH = 640;
const LABEL_HEIGHT = 96;
const LABEL_HORIZONTAL_PADDING = 32;
const LABEL_FONT = '500 30px "JetBrains Mono", monospace';

/**
 * Renders monospaced text onto a billboarded Three.js sprite sized to the
 * measured string width while keeping the world-units-per-pixel scale of the
 * 640 px reference canvas.
 *
 * @param {string} text
 * @param {string} color
 * @param {number} width - World width of a 640 px reference canvas
 * @param {boolean} [receivesFog=true]
 * @returns {THREE.Sprite}
 */
export function createLabel(text, color, width, receivesFog = true) {
  const canvas = createCanvas(LABEL_REFERENCE_WIDTH, LABEL_HEIGHT);
  const context = canvas.getContext('2d');
  context.font = LABEL_FONT;
  const textWidth = context.measureText(text).width;
  const canvasWidth = Math.ceil(textWidth) + LABEL_HORIZONTAL_PADDING;

  canvas.width = canvasWidth;
  context.font = LABEL_FONT;
  context.fillStyle = color;
  context.textAlign = 'center';
  context.fillText(text, canvasWidth / 2, 58);

  const worldPerPixel = width / LABEL_REFERENCE_WIDTH;
  const sprite = new THREE.Sprite(
    makeMaterial(THREE.SpriteMaterial, {
      map: createCanvasTexture(canvas),
      fog: receivesFog,
      ...ADDITIVE_BLENDING,
    }),
  );
  sprite.scale.set(canvasWidth * worldPerPixel, LABEL_HEIGHT * worldPerPixel, 1);
  sprite.userData.label = text;
  return sprite;
}

function createGlowTexture() {
  const canvas = createCanvas(64);
  const context = canvas.getContext('2d');
  const gradient = context.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, '#fff');
  gradient.addColorStop(0.4, 'rgba(255,255,255,.5)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, 64, 64);
  return createCanvasTexture(canvas);
}

export const glowTexture = createGlowTexture();
