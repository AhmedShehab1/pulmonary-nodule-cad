import { createBeat01 } from './01-title.js';
import { createBeat02 } from './02-accuracy-trap.js';
import { createBeat03 } from './03-balance-alone.js';
import { createBeat04 } from './04-augmentation.js';
import { createBeat05 } from './05-small-data-misled.js';
import { createBeat06 } from './06-honest-cost.js';
import { createBeat07 } from './07-held-out-verdict.js';
import { createBeat08 } from './08-what-it-missed.js';
import { createBeat09 } from './09-handoff.js';

const BEAT_BUILDERS = [
  createBeat01,
  createBeat02,
  createBeat03,
  createBeat04,
  createBeat05,
  createBeat06,
  createBeat07,
  createBeat08,
  createBeat09,
];

/**
 * Builds the ordered 9-beat Act II sequence directly from loaded JSON metrics
 * and texture availability flags (rendering explicit `data missing` states if
 * any source asset failed to load).
 */
export function buildBeats(metrics, textures = {}) {
  return BEAT_BUILDERS.map((build) => build(metrics, textures));
}
