import { createCalibratedTexture } from '../../presentation/shared/displayCalibration.js';
import { createCanvas } from '../../presentation/shared/materials.js';
import { buildAct2Metrics } from './data/metrics.js';

const ACT2_ASSETS_PREFIX = 'presentation/assets/act-2';
const ACT2_ASSETS_BASE = `../${ACT2_ASSETS_PREFIX}`;
const FETCH_TIMEOUT_MS = 4000;

const REQUIRED_COMMENTS = Object.freeze([
  'unbalanced_baseline_s1',
  'balanced_only_s1',
  'balanced_aug_s1',
  'balanced_aug_s2',
  'balanced_aug_nonoise_s1',
  'balanced_aug_nonoise_s2',
  'balanced_aug_nonoise_e30_s1',
]);

function createAssetLog(mode) {
  return { mode, requested: [], loaded: [], failed: [] };
}

function toRepoPath(relPath) {
  return `${ACT2_ASSETS_PREFIX}/${relPath}`;
}

function recordLoaded(log, relPath) {
  const fullPath = toRepoPath(relPath);
  log.requested.push(fullPath);
  log.loaded.push(fullPath);
}

function recordMissing(log, relPath, reason) {
  const fullPath = toRepoPath(relPath);
  log.requested.push(fullPath);
  log.failed.push({ path: fullPath, reason: String(reason) });
  console.error(`[act-2] data missing: failed to load ${fullPath} (${reason})`);
}

async function fetchJsonAsset(relPath, log) {
  try {
    const response = await fetch(`${ACT2_ASSETS_BASE}/${relPath}`, {
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (!response.ok) {
      recordMissing(log, relPath, `HTTP ${response.status}`);
      return null;
    }
    const parsed = await response.json();
    recordLoaded(log, relPath);
    return parsed;
  } catch (err) {
    recordMissing(log, relPath, err?.message || err);
    return null;
  }
}

function readEmbeddedAsset(value, relPath, log) {
  if (value == null) {
    recordMissing(log, relPath, 'missing from embedded bundle');
    return null;
  }
  recordLoaded(log, relPath);
  return value;
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Image load failed: ${src.slice(0, 50)}`));
    img.src = src;
  });
}

function isPositiveInt(value) {
  return Number.isInteger(value) && value > 0;
}

function isValidAtlasLayout(layout, atlasImg) {
  if (!layout || !atlasImg) {
    return false;
  }
  const { columns, tile_width: tileWidth, tile_height: tileHeight } = layout;
  const dimsOk = isPositiveInt(columns) && isPositiveInt(tileWidth) && isPositiveInt(tileHeight);
  return dimsOk && atlasImg.naturalWidth === columns * tileWidth && atlasImg.naturalHeight === tileHeight;
}

function extractAtlasTile(atlasImg, tileIdx, tileWidth, tileHeight) {
  const canvas = createCanvas(tileWidth, tileHeight);
  canvas
    .getContext('2d')
    .drawImage(atlasImg, tileIdx * tileWidth, 0, tileWidth, tileHeight, 0, 0, tileWidth, tileHeight);
  return createCalibratedTexture(canvas, { nearest: true });
}

function sliceAtlasIntoTextures(atlasImg, atlasLayout, relPath, log) {
  if (!isValidAtlasLayout(atlasLayout, atlasImg)) {
    recordMissing(log, relPath, 'invalid atlas layout or image dimensions');
    return null;
  }
  const { columns, tile_width: tileWidth, tile_height: tileHeight } = atlasLayout;
  return Array.from({ length: columns }, (_, tileIdx) =>
    extractAtlasTile(atlasImg, tileIdx, tileWidth, tileHeight),
  );
}

function indexRunsByComment(runsIndex) {
  const byComment = {};
  for (const entry of runsIndex?.runs || []) {
    if (entry.comment) {
      byComment[entry.comment] = entry;
    }
  }
  return byComment;
}

function findWinnerEntry(runsIndex) {
  return (runsIndex?.runs || []).find(
    (entry) => Array.isArray(entry.files) && entry.files.includes('eval_test.json'),
  );
}

function hasEvalTest(entry) {
  return Array.isArray(entry?.files) && entry.files.includes('eval_test.json');
}

function readOptionalEmbeddedTest(runData, entry, log) {
  if (!hasEvalTest(entry)) {
    return null;
  }
  return readEmbeddedAsset(runData && runData.eval_test, `runs/${entry.run_name}/eval_test.json`, log);
}

function readOptionalEmbeddedCurves(embedded, entry, log) {
  if (entry.comment !== 'balanced_only_s1') {
    return null;
  }
  const curvesMap = embedded.curves || {};
  return readEmbeddedAsset(curvesMap[entry.run_name], `curves/${entry.run_name}.json`, log);
}

function unpackEmbeddedRun(embedded, entry, log) {
  const name = entry.run_name;
  const runData = (embedded.runs && embedded.runs[name]) || {};
  return {
    runName: name,
    runSummary: readEmbeddedAsset(runData.run_summary, `runs/${name}/run_summary.json`, log),
    evalVal: readEmbeddedAsset(runData.eval_val, `runs/${name}/eval_val.json`, log),
    evalTest: readOptionalEmbeddedTest(runData, entry, log),
    curves: readOptionalEmbeddedCurves(embedded, entry, log),
  };
}

async function fetchHttpRun(entry, log) {
  if (!entry?.run_name) {
    return null;
  }
  const name = entry.run_name;
  const [runSummary, evalVal, evalTest, curves] = await Promise.all([
    fetchJsonAsset(`runs/${name}/run_summary.json`, log),
    fetchJsonAsset(`runs/${name}/eval_val.json`, log),
    hasEvalTest(entry) ? fetchJsonAsset(`runs/${name}/eval_test.json`, log) : Promise.resolve(null),
    entry.comment === 'balanced_only_s1'
      ? fetchJsonAsset(`curves/${name}.json`, log)
      : Promise.resolve(null),
  ]);
  return { runName: name, runSummary, evalVal, evalTest, curves };
}

function buildCropRef(cropsMeta, key, embeddedImages, mode) {
  const file = cropsMeta?.[key]?.atlas_file;
  if (!file) {
    return { relPath: `crops/${key}_atlas.png`, src: null };
  }
  const relPath = `crops/${file}`;
  if (mode === 'embedded') {
    const imgKey = key === 'protagonist' ? 'protagAtlas' : 'failureAtlas';
    return { relPath, src: embeddedImages?.[imgKey] || null };
  }
  return { relPath, src: `${ACT2_ASSETS_BASE}/${relPath}` };
}

function buildFromEmbedded(embedded, log) {
  const runsIndex = readEmbeddedAsset(embedded.runsIndex, 'runs/index.json', log);
  const cropsMeta = readEmbeddedAsset(embedded.cropsMeta, 'crops/act2_crops.json', log);
  const byComment = indexRunsByComment(runsIndex);
  const runs = {};
  for (const comment of REQUIRED_COMMENTS) {
    const entry = byComment[comment];
    if (!entry) {
      recordMissing(log, `runs/${comment}`, 'run entry missing from runs/index.json');
    } else {
      runs[comment] = unpackEmbeddedRun(embedded, entry, log);
    }
  }
  const winnerEntry = findWinnerEntry(runsIndex);
  runs.winner = winnerEntry ? runs[winnerEntry.comment] || unpackEmbeddedRun(embedded, winnerEntry, log) : null;

  return {
    runs,
    cropsMeta,
    protagCrop: buildCropRef(cropsMeta, 'protagonist', embedded.cropImages, 'embedded'),
    failureCrop: buildCropRef(cropsMeta, 'failure_case', embedded.cropImages, 'embedded'),
  };
}

async function fetchHttpBundle(log) {
  const [runsIndex, cropsMeta] = await Promise.all([
    fetchJsonAsset('runs/index.json', log),
    fetchJsonAsset('crops/act2_crops.json', log),
  ]);
  const byComment = indexRunsByComment(runsIndex);
  const runs = {};
  const entries = await Promise.all(
    REQUIRED_COMMENTS.map(async (comment) => {
      const entry = byComment[comment];
      if (!entry) {
        recordMissing(log, `runs/${comment}`, 'run entry missing from runs/index.json');
        return [comment, null];
      }
      return [comment, await fetchHttpRun(entry, log)];
    }),
  );
  for (const [comment, data] of entries) {
    if (data) {
      runs[comment] = data;
    }
  }
  const winnerEntry = findWinnerEntry(runsIndex);
  runs.winner = winnerEntry ? runs[winnerEntry.comment] || (await fetchHttpRun(winnerEntry, log)) : null;

  return {
    runs,
    cropsMeta,
    protagCrop: buildCropRef(cropsMeta, 'protagonist', null, 'http'),
    failureCrop: buildCropRef(cropsMeta, 'failure_case', null, 'http'),
  };
}

function errorReason(err) {
  return err && err.message ? err.message : String(err);
}

async function loadOneAtlas(cropRef, atlasLayout, log) {
  const relPath = (cropRef && cropRef.relPath) || 'crops/unknown.png';
  if (!cropRef || !cropRef.src) {
    recordMissing(log, relPath, 'missing atlas source');
    return null;
  }
  try {
    const img = await loadImageElement(cropRef.src);
    const slices = sliceAtlasIntoTextures(img, atlasLayout, relPath, log);
    if (slices) {
      recordLoaded(log, relPath);
    }
    return slices;
  } catch (err) {
    recordMissing(log, relPath, errorReason(err));
    return null;
  }
}

async function resolveRawBundle() {
  const embedded = globalThis.__EMBEDDED_ACT2_ASSETS__;
  if (embedded) {
    const log = createAssetLog('embedded');
    return { bundle: buildFromEmbedded(embedded, log), assetLog: log };
  }
  const log = createAssetLog('http');
  if (globalThis.location?.protocol === 'file:') {
    recordMissing(log, 'runs/index.json', 'cannot fetch over file:// without embedded bundle');
    recordMissing(log, 'crops/act2_crops.json', 'cannot fetch over file:// without embedded bundle');
    return { bundle: { runs: {}, cropsMeta: null, protagCrop: null, failureCrop: null }, assetLog: log };
  }
  return { bundle: await fetchHttpBundle(log), assetLog: log };
}

/**
 * Loads all Act II runs, curves, and de-identified crop assets (never touching
 * `crops/manifest.json` or any `series_uid`) from either the inlined offline
 * bundle or `../presentation/assets/act-2/`. Records every asset read and logs
 * any failure via `console.error` without substituting fallback metrics.
 */
export async function loadAct2Assets() {
  const { bundle, assetLog } = await resolveRawBundle();
  const atlasLayout = bundle.cropsMeta?.atlas_layout || null;
  const [protagonistSlices, failureSlices] = await Promise.all([
    loadOneAtlas(bundle.protagCrop, atlasLayout, assetLog),
    loadOneAtlas(bundle.failureCrop, atlasLayout, assetLog),
  ]);
  globalThis.__ACT2_ASSET_LOG__ = assetLog;

  const metrics = buildAct2Metrics(bundle);
  const textures = {
    protagonistSlices,
    failureSlices,
    protagonistMissing: !protagonistSlices,
    failureMissing: !failureSlices,
  };
  return { metrics, textures, assetLog };
}
