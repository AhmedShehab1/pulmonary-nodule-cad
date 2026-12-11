export default {
  shortTitle: 'Patient-Level Validation Split',
  headline: 'Hold some out.',
  subtitle: 'Every 10th CT scan (sorted by series_uid) goes to validation — zero scan leakage.',
  metric: 'val_stride = 10 → sorted(series_uids)[::10]',
  footnote: 'Each cube represents one CT scan (series_uid); no scan contributes crops to both splits.',
  state: { arc: 1 },
  camera: [0, 1.2, 7.8],
  lookAt: [0, -0.4, 0],
  delayed: [{ delayMs: 1300, state: { lift: 1 } }],
  notes: `<b>Patient/scan-level split</b> (<code>_split_by_series</code> in <code>src/pulmonary_cad/data/datasets.py</code>, merged on <code>main</code>): collects unique <code>series_uid</code> values, sorts them, and assigns every <code>val_stride</code>-th scan (<code>series_uids[::10]</code>) to validation so no CT scan contributes crops to both splits. This avoids the patient-level leakage of candidate-level striding (<code>candidateInfo_list[::val_stride]</code> in Stevens et al.).<br><b>Nodule sizes &amp; principles.</b> LUNA16 annotates nodules ≥ 3 mm (~3.25 mm to ~32.27 mm in <code>annotations.csv</code>, plus 0.0 mm unmatched positive candidates). Holding out whole scans ensures (1) both splits span real anatomical variation, (2) neither is artificially filtered, and (3) zero patient/scan leakage across train and validation.<br><b>Subset-order gotcha.</b> Because <code>require_on_disk=True</code> filters to extracted subsets, the sorted <code>series_uid</code> set changes when additional subsets are staged.<br><b>Visual inspection</b> (<code>pulmonary_cad/visualization/slices.py</code>: <code>findPositiveSamples</code>, <code>showCandidate</code>) catches pipeline bugs early before GPU training.`,
};
