export default {
  shortTitle: 'Stitching Ground Truth',
  headline: 'Two CSVs, one ground truth.',
  subtitle: 'Centers never match exactly — so we match by box, not distance.',
  metric: 'Δ ≤ diameter / 4 (per axis)',
  state: { csv: 1, gap: 2.35 },
  camera: [0, 0, 6.8],
  delayed: [{ delayMs: 1300, state: { lasers: 1 } }],
  notes: `<b>Two files.</b> candidates.csv (~551,065 rows) and annotations.csv (~1,186 rows: seriesuid, (X, Y, Z) mm, diameter_mm for ~1,200 nodules) must be stitched before training.<br><b>Fuzzy matching.</b> Center coordinates for the same nodule differ between files. <code>getCandidateInfoList()</code> groups annotations by series_uid and matches when every axis delta satisfies Δ ≤ diameter/4 — a bounding-box check, not Euclidean distance. Unmatched nodules default to 0.0 mm.<br><b>Clean interface.</b> <code>CandidateInfoTuple(isNodule_bool, diameter_mm, series_uid, center_xyz)</code> isolates data sanitization from training code.<br><b>Filtering/caching/sorting.</b> <code>require_on_disk=True</code> skips subsets not downloaded; <code>@functools.lru_cache(1)</code> caches the list; <code>sort(reverse=True)</code> puts true nodules first (largest → 0.0 mm), then non-nodules — enabling stratified slicing.`,
};
