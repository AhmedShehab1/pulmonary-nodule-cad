/**
 * Complete tweenable Act II state schema. Every state property overridden by a
 * beat must be listed here so `createTimeline` interpolates cleanly across beats.
 */
export const DEFAULT_STATE = Object.freeze({
  camX: 0,
  camY: 0.72,
  camZ: 7.0,
  lookX: 0,
  lookY: 0.18,
  lookZ: 0,
  orbit: 0,

  protagCube: 0,
  failureCube: 0,
  cubeX: 0,
  cubeY: 0.72,
  cubeZ: 0,
  cubeScale: 1,
  solidRing: 0,
  dashedRing: 0,
  brackets: 0,
  noduleGlow: 0,

  trapCloud: 0,
  ringsOpacity: 0,
  litRings: 0,
  ringsX: 0,
  ringsY: 0.72,
  ringsScale: 1,

  sampler: 0,
  ribbons: 0,
  ghosts: 0,
  pilotFlip: 0,

  froc: 0,
  frocTest: 0,
  frocOp: 0,

  meter: 0,
  meterScore: 0,

  portals: 0,

  bloom: 0.55,
});
