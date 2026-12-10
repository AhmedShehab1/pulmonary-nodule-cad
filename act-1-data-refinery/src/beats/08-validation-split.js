export default {
  shortTitle: 'Strided Validation Split',
  headline: 'Hold some out.',
  subtitle: 'Sorted nodules, 32 mm down to 4 mm and 0.0 mm. Every 10th goes to validation.',
  metric: 'val_stride = 10 → [::val_stride]',
  footnote: 'Illustrated at nodule level — in medical tasks, split at the patient/CT level to prevent leakage.',
  state: { arc: 1 },
  camera: [0, 1.2, 7.8],
  lookAt: [0, -0.4, 0],
  delayed: [{ delayMs: 1300, state: { lift: 1 } }],
  notes: `<b>Strided split</b> (<code>LunaDataset.__init__</code>): copies getCandidateInfoList() (so the cached list isn’t mutated), assigns every N-th sample (<code>[::val_stride]</code>, e.g. 10) to validation and deletes those indices from training. Because the list is sorted by class and diameter, both sets get balanced nodule sizes (~32 mm down to 4 mm, plus unmeasured 0.0 mm).<br><b>Three principles.</b> (1) Both splits cover the full variation of real inputs. (2) Neither contains unrepresentative samples unless testing outlier robustness. (3) No leakage — never put the same sample or multiple crops of one nodule in both sets. <b>Caveat:</b> in many medical tasks, split at the patient/CT level so one patient isn’t in both sets.<br><b>Subset-order gotcha.</b> candidateInfo_list only includes scans on disk, so sample indices shift when more LUNA subsets are decompressed.<br><b>Visual inspection</b> (vis.py/Matplotlib) early catches faulty assumptions before hours of training.`,
};
