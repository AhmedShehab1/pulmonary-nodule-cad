import { createCalibratedTexture } from '../../presentation/shared/displayCalibration.js';
import { createCanvas } from '../../presentation/shared/materials.js';
import { CROP_SLICES } from './config/constants.js';
import { buildAct2Metrics } from './data/metrics.js';

const ACT2_ASSETS_BASE = '../presentation/assets/act-2';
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

async function fetchJson(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} loading ${url}`);
  }
  return response.json();
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image ${src.slice(0, 64)}`));
    img.src = src;
  });
}

function resolveAtlasDimensions(atlasImg, atlasLayout = {}) {
  const columns = atlasLayout.columns ?? CROP_SLICES;
  const tileWidth = atlasLayout.tile_width ?? Math.floor(atlasImg.naturalWidth / columns);
  const tileHeight = atlasLayout.tile_height ?? atlasImg.naturalHeight;
  return { columns, tileWidth, tileHeight };
}

function isValidAtlasDimensions({ columns, tileWidth, tileHeight }) {
  return columns === CROP_SLICES && tileWidth > 0 && tileHeight > 0;
}

function extractAtlasTile(atlasImg, tileIdx, tileWidth, tileHeight) {
  const canvas = createCanvas(tileWidth, tileHeight);
  canvas
    .getContext('2d')
    .drawImage(atlasImg, tileIdx * tileWidth, 0, tileWidth, tileHeight, 0, 0, tileWidth, tileHeight);
  return createCalibratedTexture(canvas, { nearest: true });
}

function sliceAtlasIntoTextures(atlasImg, atlasLayout) {
  const dims = resolveAtlasDimensions(atlasImg, atlasLayout);
  if (!isValidAtlasDimensions(dims)) {
    return null;
  }
  return Array.from({ length: dims.columns }, (_, tileIdx) =>
    extractAtlasTile(atlasImg, tileIdx, dims.tileWidth, dims.tileHeight),
  );
}

function indexRunsByComment(runsIndex) {
  const byComment = {};
  for (const entry of runsIndex.runs || []) {
    if (entry.comment) {
      byComment[entry.comment] = entry;
    }
  }
  return byComment;
}

function findWinnerEntry(runsIndex) {
  return (runsIndex.runs || []).find(
    (entry) => Array.isArray(entry.files) && entry.files.includes('eval_test.json'),
  );
}

function unpackEmbeddedRun(embedded, entry) {
  const runData = embedded.runs[entry.run_name] || {};
  return {
    runName: entry.run_name,
    runSummary: runData.run_summary || null,
    evalVal: runData.eval_val || null,
    evalTest: runData.eval_test || null,
    curves: (embedded.curves && embedded.curves[entry.run_name]) || null,
  };
}

async function fetchHttpRun(entry) {
  const runBase = `${ACT2_ASSETS_BASE}/runs/${entry.run_name}`;
  const hasTest = Array.isArray(entry.files) && entry.files.includes('eval_test.json');
  const needsCurves = entry.comment === 'balanced_only_s1' || hasTest;
  const [runSummary, evalVal, evalTest, curves] = await Promise.all([
    fetchJson(`${runBase}/run_summary.json`),
    fetchJson(`${runBase}/eval_val.json`),
    hasTest ? fetchJson(`${runBase}/eval_test.json`) : Promise.resolve(null),
    needsCurves ? fetchJson(`${ACT2_ASSETS_BASE}/curves/${entry.run_name}.json`) : Promise.resolve(null),
  ]);
  return { runName: entry.run_name, runSummary, evalVal, evalTest, curves };
}

function buildFromEmbedded(embedded) {
  const byComment = indexRunsByComment(embedded.runsIndex);
  const runs = {};
  for (const comment of REQUIRED_COMMENTS) {
    runs[comment] = unpackEmbeddedRun(embedded, byComment[comment]);
  }
  const winnerEntry = findWinnerEntry(embedded.runsIndex);
  runs.winner = unpackEmbeddedRun(embedded, winnerEntry);

  const images = embedded.cropImages || {};
  return {
    runs,
    cropsMeta: embedded.cropsMeta,
    protagAtlasSrc: images.protagAtlas || null,
    failureAtlasSrc: images.failureAtlas || null,
  };
}

async function fetchHttpBundle() {
  const [runsIndex, cropsMeta] = await Promise.all([
    fetchJson(`${ACT2_ASSETS_BASE}/runs/index.json`),
    fetchJson(`${ACT2_ASSETS_BASE}/crops/act2_crops.json`),
  ]);
  const byComment = indexRunsByComment(runsIndex);
  const fetchedEntries = await Promise.all(
    REQUIRED_COMMENTS.map(async (comment) => [comment, await fetchHttpRun(byComment[comment])]),
  );
  const runs = Object.fromEntries(fetchedEntries);
  const winnerEntry = findWinnerEntry(runsIndex);
  runs.winner = runs[winnerEntry.comment] || (await fetchHttpRun(winnerEntry));

  return {
    runs,
    cropsMeta,
    protagAtlasSrc: `${ACT2_ASSETS_BASE}/crops/${cropsMeta.protagonist.atlas_file}`,
    failureAtlasSrc: `${ACT2_ASSETS_BASE}/crops/${cropsMeta.failure_case.atlas_file}`,
  };
}

function hasEmbeddedAct2Bundle(embedded) {
  return Boolean(embedded?.runsIndex && embedded?.cropsMeta);
}

function isFileProtocol() {
  return globalThis.location?.protocol === 'file:';
}

async function resolveRawBundle() {
  const embedded = globalThis.__EMBEDDED_ACT2_ASSETS__;
  if (hasEmbeddedAct2Bundle(embedded)) {
    return buildFromEmbedded(embedded);
  }
  if (isFileProtocol()) {
    return null;
  }
  try {
    return await fetchHttpBundle();
  } catch {
    return null;
  }
}

async function loadCropTextures(bundle) {
  const layout = bundle.cropsMeta.atlas_layout;
  const [protagImg, failureImg] = await Promise.all([
    bundle.protagAtlasSrc ? loadImageElement(bundle.protagAtlasSrc) : Promise.resolve(null),
    bundle.failureAtlasSrc ? loadImageElement(bundle.failureAtlasSrc) : Promise.resolve(null),
  ]);
  return {
    protagonistSlices: protagImg ? sliceAtlasIntoTextures(protagImg, layout) : null,
    failureSlices: failureImg ? sliceAtlasIntoTextures(failureImg, layout) : null,
  };
}

/**
 * Loads all Act II runs, curves, and de-identified crop assets (never touching
 * `crops/manifest.json` or any `series_uid`) from either the inlined offline
 * bundle or `../presentation/assets/act-2/`.
 */
export async function loadAct2Assets() {
  const bundle = await resolveRawBundle();
  if (!bundle) {
    return null;
  }
  const metrics = buildAct2Metrics(bundle);
  const textures = await loadCropTextures(bundle);
  return { metrics, textures };
}
