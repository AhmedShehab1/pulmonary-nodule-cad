export default {
  shortTitle: 'Two-Tier Cache Speedup',
  headline: 'Pay the cost once.',
  subtitle: 'lru_cache(maxsize=1) in RAM → gzip FanoutCache on disk · ~50× speedup (reported in Stevens et al., Deep Learning with PyTorch)',
  metric: '~2²⁵ int16 values → 73,728 (~2¹⁶) float32 values',
  state: { monolith: 1 },
  camera: [0.4, 0.2, 8.6],
  lookAt: [0.4, -0.75, 0],
  notes: `<b>Two-tier caching.</b> <code>_get_ct_cached(series_uid, data_dir)</code> (wrapped by <code>getCt(series_uid)</code>) uses in-memory <code>@functools.lru_cache(maxsize=1, typed=True)</code> to keep one <code>Ct</code> in RAM — fast for series-ordered passes, misses often if randomized. <code>getCtRawCandidate(...)</code> memoizes into an on-disk <code>diskcache.FanoutCache</code> (64 shards, <code>GzipDisk</code>, cache handle cached with <code>maxsize=4</code>) under <code>LUNA_CACHE_DIR</code> to persist cropped <code>(32, 48, 48)</code> chunks; after pass 1 (warmed via <code>pulmonary-cad-prepcache</code>), <code>getCt</code> is never called again. The ~50× speedup figure is reported in Stevens et al., <i>Deep Learning with PyTorch</i> (Ch. 10); because our cache uses gzip compression (<code>GzipDisk</code>), the book’s figure may differ on our hardware until benchmarked with <code>scripts/benchmark_cache.py</code>.<br><b>Why disk wins.</b> Reading one float32 crop (<code>32 × 48 × 48 = 73,728</code> values, ~2¹⁶, 288 KiB) beats loading a full int16 CT (e.g. <code>512 × 512 × 128 = 2²⁵</code> values, ~64 MiB), casting to float32, and slicing.<br><b>Cold vs warm.</b> Cold-cache timing depends on sample order (<code>warm_candidate_cache</code> sorts by <code>series_uid</code> so <code>lru_cache(maxsize=1)</code> hits); warm-cache reads are fast regardless of order.<br><b>Invalidation.</b> If extraction/preprocessing changes materially, clear <code>LUNA_CACHE_DIR</code> or stale chunks keep being served.`,
};
