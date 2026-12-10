export default {
  shortTitle: 'The 50× Speedup Engine',
  headline: 'Pay the cost once.',
  subtitle: 'lru_cache(1) in RAM → diskcache on disk · ~50× speedup',
  metric: '~2²⁵ int16 values → ~2¹⁵ float32 values',
  state: { monolith: 1 },
  camera: [0.4, 0.2, 8.6],
  lookAt: [0.4, -0.75, 0],
  notes: `<b>Two-tier caching (~50×).</b> <code>getCt(series_uid)</code>: in-memory <code>@functools.lru_cache(1)</code>, one Ct in RAM — fast for sequential hits, misses often if order is randomized. <code>getCtRawCandidate(...)</code>: on-disk <code>@raw_cache.memoize</code> (diskcache) persisting cropped 32×48×48 chunks in <code>data-unversioned/cache</code>; after pass 1, getCt is never called again.<br><b>Why disk wins.</b> Reading a small float32 chunk (~2¹⁵ values) beats loading a whole int16 CT (~2²⁵), casting to float32 and slicing.<br><b>Cold vs warm.</b> Cold-cache timing depends on sample order (shuffling before pass 1 defeats the 1-entry lru_cache); warm-cache runs are fast regardless of order.<br><b>Invalidation.</b> If extraction/preprocessing logic changes materially, manually delete <code>data-unversioned/cache</code> or stale chunks keep being served.`,
};
