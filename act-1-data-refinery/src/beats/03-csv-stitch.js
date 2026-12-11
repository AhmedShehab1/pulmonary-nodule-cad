export default {
  shortTitle: 'Stitching Ground Truth',
  headline: 'Two CSVs, one ground truth.',
  subtitle: 'Centers never match exactly — so we match by box, not distance.',
  metric: 'Δ ≤ diameter / 4 (per axis)',
  state: { csv: 1, gap: 2.35 },
  camera: [0, 0, 6.8],
  delayed: [{ delayMs: 1300, state: { lasers: 1 } }],
  notes: `<b>Two files.</b> <code>candidates.csv</code> (LUNA16 V1: 551,065 rows, 1,351 positive candidates; project target <code>candidates_V2.csv</code> pending Colab verification) and <code>annotations.csv</code> (1,186 annotated nodules: seriesuid, (X, Y, Z) mm, diameter_mm) are stitched before training.<br><b>Fuzzy matching.</b> Center coordinates for the same nodule differ between files. <code>getCandidateInfoList()</code> groups annotations by <code>series_uid</code> and matches when every axis delta satisfies Δ ≤ diameter/4 — a bounding-box check, not Euclidean distance. Unmatched positive candidates default to 0.0 mm.<br><b>Clean interface.</b> <code>CandidateInfoTuple(isNodule_bool, diameter_mm, series_uid, center_xyz)</code> isolates data sanitization from training code.<br><b>Filtering/caching/sorting.</b> <code>require_on_disk=True</code> skips subsets not downloaded; <code>@functools.lru_cache(maxsize=2)</code> caches the list; <code>sort(reverse=True)</code> orders positive candidates first (largest diameter → 0.0 mm), then negatives.`,
};
