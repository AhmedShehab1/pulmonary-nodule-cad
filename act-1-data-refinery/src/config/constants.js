export const CT_SIZE = 512;
export const NODULE_PIXEL = Object.freeze({ pixelX: 150, pixelY: 226 });
export const LUNGS = Object.freeze([
  Object.freeze({ centerX: 168, rotation: -0.08, hilumX: 214, hilumAngle: Math.PI }),
  Object.freeze({ centerX: 344, rotation: 0.08, hilumX: 298, hilumAngle: 0 }),
]);

export const SLICE_COUNT = 14;
export const CANDIDATE_POINT_COUNT = 3000;
export const LATTICE_HALF = 2.5;
export const CROP_WIDTH = 0.9;
export const CROP_DEPTH = 0.6;
export const CROP_SLICES = 8;
export const CROP_PULL_TARGET = Object.freeze([0, 0.1, 1.2]);
export const CROP_STREAM_COUNT = 36;
export const SPLIT_CUBE_COUNT = 28;
