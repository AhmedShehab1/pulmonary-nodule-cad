export default {
  shortTitle: 'The Haystack',
  headline: '99.9999% of a CT scan is not a nodule.',
  subtitle: '754,975 candidates (V2). 1,557 positive candidates — several can hit one nodule.',
  metric: 'candidates_V2.csv · class: 1 = positive candidate · 0 = non-nodule',
  state: { stack: 0.05, separation: 1.2, spread: 1, cloud: 1, orbit: 0.6 },
  camera: [0, 0, 8.5],
  delayed: [{ delayMs: 800, state: { needles: 1 } }],
  notes: `<b>Why crop.</b> Up to 99.9999% of CT voxels are not part of a nodule (Stevens et al., <i>Deep Learning with PyTorch</i>, Ch. 10), and networks need fixed-size inputs — so each candidate is cropped around its center instead of feeding the whole volume.<br><b>candidates_V2.csv.</b> The project uses LUNA16’s <code>candidates_V2.csv</code> (configured via <code>CANDIDATES_CSV_FILENAME</code> in <code>src/pulmonary_cad/config.py</code>): 754,975 rows and 1,557 positive candidates (0.2062%, class = 1) across 888 scans; several positive candidates can fall on one of the 1,186 annotated nodules (in 601 scans) in <code>annotations.csv</code>.<br><b>V2 recall ceiling.</b> Per the LUNA16 data page (<code>luna16.grand-challenge.org/Data/</code>), the V2 candidate list detects 1,166 of 1,186 annotated nodules (about 98.3%, vs 1,120 / ~94.4% for V1), so the candidate list itself caps recall near 98%. The <i>Deep Learning with PyTorch</i> walkthrough uses V1 (551,065 rows, 1,351 positives), so our counts differ from the book’s.<br><b>Visual honesty.</b> The 3,000 cyan points and 7 amber needles are a visual metaphor, not to scale.`,
};
