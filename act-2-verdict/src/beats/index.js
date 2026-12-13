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
 * Builds the ordered 9-beat Act II sequence directly from loaded JSON metrics.
 */
export function buildBeats(metrics) {
  return BEAT_BUILDERS.map((build) => build(metrics));
}

export function buildUnavailableBeats() {
  return [
    {
      shortTitle: 'Assets Unavailable',
      headline: 'Act II — The Verdict',
      subtitle: 'Serve from the repository root over HTTP or open the offline bundle dist/act-2.html.',
      metric: 'No recorded Act II JSON loaded (zero hand-typed fallback metrics)',
      footnote: 'LUNA16 (CC BY 4.0) · LIDC-IDRI (CC BY 3.0) · Research prototype, not a diagnostic tool.',
      state: { portals: 1 },
      camera: [0, 1.2, 3.5],
      lookAt: [0, -1.3, -14],
      notes: 'Act II reads all numbers dynamically from <code>presentation/assets/act-2/</code>.',
    },
  ];
}
