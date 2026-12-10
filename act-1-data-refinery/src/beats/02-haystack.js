export default {
  shortTitle: 'The Haystack',
  headline: '99.9999% of a CT scan is not a nodule.',
  subtitle: '551,065 candidates. 1,351 are real nodules.',
  metric: 'class: 1 = nodule · 0 = non-nodule',
  state: { stack: 0.05, separation: 1.2, spread: 1, cloud: 1, orbit: 0.6 },
  camera: [0, 0, 8.5],
  delayed: [{ delayMs: 800, state: { needles: 1 } }],
  notes: `<b>Why crop.</b> Up to 99.9999% of CT voxels are not part of a nodule, and networks need fixed-size inputs — so each candidate is cropped around its center instead of feeding the whole volume.<br><b>candidates.csv.</b> ~551,065 rows: seriesuid, (X, Y, Z) in mm, binary class (1 = nodule [1,351], 0 = non-nodule).<br><b>Visual honesty.</b> The 3,000 cyan points and 7 amber needles are a visual metaphor, not to scale — the real counts are on screen.`,
};
