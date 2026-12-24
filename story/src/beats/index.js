import { createClassifierBeats } from './classifier.js';
import { createDataBeats } from './data.js';
import { createHuntBeats } from './hunt.js';
import { createSegmentationBeats } from './segmentation.js';

export const STAGES = ['The hunt', 'The data', 'The judge', 'The scout', 'The exam'];

/** Every scene in order. Each one is `{ headline, subtitle, metric, notes, volume, draw(d, t, view) }`. */
export function createBeats(assets) {
  return [
    ...createHuntBeats(assets),
    ...createDataBeats(assets),
    ...createClassifierBeats(assets),
    ...createSegmentationBeats(assets),
  ].map((beat) => ({ metric: '', footnote: '', ...beat }));
}
