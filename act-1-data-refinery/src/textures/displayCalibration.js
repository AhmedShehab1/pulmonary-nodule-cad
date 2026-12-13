import * as THREE from 'three';
import { createCanvasTexture } from '../../../presentation/shared/materials.js';

const STAGE_EXPOSURE = 1.1;
const BLOOM_SAFE_LINEAR_MAX = 0.64;

function srgbToLinear(channel) {
  return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
}

function linearToSrgb(channel) {
  const clamped = Math.max(0, Math.min(1, channel));
  return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * clamped ** (1 / 2.4) - 0.055;
}

function evaluateThreeAces(linearValue, exposure) {
  const v = linearValue * (exposure / 0.6);
  const a = v * (v + 0.0245786) - 0.000090537;
  const b = v * (0.983729 * v + 0.432951) + 0.238081;
  return Math.max(0, Math.min(1, a / b));
}

function invertThreeAces(targetLinear, exposure, maxLinear) {
  const maxOutput = evaluateThreeAces(maxLinear, exposure);
  const y = Math.min(targetLinear, maxOutput);
  const quadA = 1 - 0.983729 * y;
  const quadB = 0.0245786 - 0.432951 * y;
  const quadC = -(0.000090537 + 0.238081 * y);
  const discriminant = Math.max(0, quadB * quadB - 4 * quadA * quadC);
  const v = (-quadB + Math.sqrt(discriminant)) / (2 * quadA);
  return Math.max(0, Math.min(maxLinear, v * (0.6 / exposure)));
}

/**
 * Builds a 256-entry sRGB LUT inverting Three.js's ACESFilmicToneMapping
 * (`exposure = 1.1`) while capping linear radiance just below the stage's
 * `UnrealBloomPass` threshold (`0.65`) so CT bone never blooms neon halos.
 */
export function buildDisplayCalibrationLut(
  exposure = STAGE_EXPOSURE,
  maxLinear = BLOOM_SAFE_LINEAR_MAX,
) {
  const lut = new Uint8Array(256);
  lut[0] = 0;
  for (let u8 = 1; u8 < 256; u8++) {
    const targetLinear = srgbToLinear(u8 / 255);
    const preCompLinear = invertThreeAces(targetLinear, exposure, maxLinear);
    lut[u8] = Math.round(linearToSrgb(preCompLinear) * 255);
  }
  return lut;
}

const DEFAULT_CALIBRATION_LUT = buildDisplayCalibrationLut();

/**
 * Applies the inverse-ACES display calibration LUT in-place to a 2D canvas
 * containing an 8-bit medical evidence image.
 */
export function applyDisplayCalibration(canvas) {
  const context = canvas.getContext('2d');
  const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
  const pixels = imageData.data;
  for (let idx = 0; idx < pixels.length; idx += 4) {
    pixels[idx] = DEFAULT_CALIBRATION_LUT[pixels[idx]];
    pixels[idx + 1] = DEFAULT_CALIBRATION_LUT[pixels[idx + 1]];
    pixels[idx + 2] = DEFAULT_CALIBRATION_LUT[pixels[idx + 2]];
  }
  context.putImageData(imageData, 0, 0);
  return canvas;
}

/**
 * Calibrates a 2D medical evidence canvas for Three.js's ACES + Bloom composer
 * and wraps it as an sRGB texture (optionally nearest-neighbor filtered).
 */
export function createCalibratedTexture(canvas, { nearest = false } = {}) {
  applyDisplayCalibration(canvas);
  const texture = createCanvasTexture(canvas);
  if (nearest) {
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
  }
  return texture;
}
