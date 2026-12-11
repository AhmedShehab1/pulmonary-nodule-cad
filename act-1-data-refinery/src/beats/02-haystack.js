export default {
  shortTitle: 'The Haystack',
  headline: '99.9999% of a CT scan is not a nodule.',
  subtitle: '551,065 candidates (V1). 1,351 positive candidates — multiple can hit one nodule.',
  metric: 'candidates.csv (V1) · class: 1 = positive candidate · 0 = non-nodule',
  state: { stack: 0.05, separation: 1.2, spread: 1, cloud: 1, orbit: 0.6 },
  camera: [0, 0, 8.5],
  delayed: [{ delayMs: 800, state: { needles: 1 } }],
  notes: `<b>Why crop.</b> Up to 99.9999% of CT voxels are not part of a nodule (Stevens et al., <i>Deep Learning with PyTorch</i>, Ch. 10), and networks need fixed-size inputs — so each candidate is cropped around its center instead of feeding the whole volume.<br><b>candidates.csv (V1).</b> The project uses LUNA16’s <code>candidates.csv</code> (V1, read by <code>src/pulmonary_cad/data/datasets.py</code>): 551,065 rows and 1,351 positive candidates (class = 1); multiple positive candidates can fall on one of the 1,186 annotated nodules in <code>annotations.csv</code>.<br><b>V1 recall ceiling.</b> The LUNA16 data page (<code>luna16.grand-challenge.org/Data/</code>) reports that the V1 candidate set detects 1,120 of the 1,186 annotated nodules (about 94.4%) while V2 detects 1,166 of 1,186 (about 98.3%), so the V1 list caps recall at roughly 94% for any model that only classifies candidates.<br><b>Visual honesty.</b> The 3,000 cyan points and 7 amber needles are a visual metaphor, not to scale.`,
};
