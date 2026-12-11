export default {
  shortTitle: 'Patient-Level Validation Split',
  headline: 'Hold some out.',
  subtitle: 'Every 10th CT scan (sorted by series_uid) goes to validation — zero scan leakage.',
  metric: 'val_stride = 10 → sorted(series_uids)[::10]',
  footnote: '28 of 888 scans shown · each cube is one CT scan (series_uid); zero scan leakage.',
  state: { arc: 1 },
  camera: [0, 1.2, 7.8],
  lookAt: [0, -0.4, 0],
  delayed: [{ delayMs: 1300, state: { lift: 1 } }],
  notes: `<b>Patient/scan-level split</b> (<code>_split_by_series</code> in <code>src/pulmonary_cad/data/datasets.py</code>): collects unique <code>series_uid</code> values, sorts them, and assigns every <code>val_stride</code>-th scan (<code>series_uids[::10]</code>) to validation so no CT scan contributes crops to both splits. Across all 888 LUNA16 scans, this assigns <b>89 scans to validation</b> (indices 0, 10, …, 880) and <b>799 scans to training</b>, avoiding the patient-level leakage of candidate-level striding (<code>candidateInfo_list[::val_stride]</code> in Stevens et al.).<br><b>Visual sample.</b> The 3D arc draws a representative sample of <b>28 of the 888 scans</b> (with scans 0, 10, and 20 lifted in amber) to illustrate the stride.<br><b>Nodule sizes &amp; principles.</b> LUNA16 annotates 1,186 nodules ≥ 3 mm across 601 scans (3.25 mm to 32.27 mm, median 6.43 mm in <code>annotations.csv</code>, plus 0.0 mm unmatched positive candidates). Holding out whole scans ensures (1) both splits span real anatomical variation, (2) neither is artificially filtered, and (3) zero patient/scan leakage across train and validation.<br><b>Subset-order gotcha.</b> Because <code>require_on_disk=True</code> filters to extracted subsets, the sorted <code>series_uid</code> set changes when additional subsets are staged.<br><b>Visual inspection</b> (<code>pulmonary_cad/visualization/slices.py</code>: <code>findPositiveSamples</code>, <code>showCandidate</code>) catches pipeline bugs early before GPU training.`,
};
