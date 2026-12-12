/**
 * Complete tweenable state schema. Every key a beat can override must exist
 * here so the timeline tween interpolates all channels smoothly back to rest.
 */
export const DEFAULT_STATE = Object.freeze({
  stack: 0,
  nodule: 0,
  separation: 0.22,
  spread: 0.3,
  cloud: 0,
  needles: 0,
  csv: 0,
  gap: 3.4,
  lasers: 0,
  slice: 0,
  sweep: 0,
  lattice: 0,
  morph: 0,
  crop: 0,
  pull: 0,
  monolith: 0,
  arc: 0,
  lift: 0,
  portals: 0,
  orbit: 0,
  camX: 0,
  camY: 0,
  camZ: 7,
  lookX: 0,
  lookY: -0.65,
  lookZ: 0,
});
