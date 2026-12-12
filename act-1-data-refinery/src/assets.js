import { createCanvas } from '../../presentation/shared/materials.js';
import { CROP_SLICES } from './config/constants.js';
import { createCalibratedTexture } from './textures/displayCalibration.js';

const ACT1_ASSETS_BASE = '../presentation/assets/act-1';
const ASSET_FETCH_TIMEOUT_MS = 2500;
const HAYSTACK_TARGET_RADIUS = 3.25;

const PROCEDURAL_BEAT02_NOTE =
  '<b>Visual honesty.</b> The 3,000 cyan points and 7 amber needles are a visual metaphor, not to scale.';
const PROCEDURAL_BEAT04_CLIP_NOTE =
  '<b>Clipping</b> <code>ct_a.clip(-1000,1000,ct_a)</code>: below −1000 (scanner out-of-field-of-view markers) → air; above +1000 (dense bone, metal implants) capped — irrelevant to lung nodules and can skew normalization layers like BatchNorm.';
const PROCEDURAL_BEAT04_NOTE =
  '<i>The slice is a procedural illustration, not a real scan.</i>';

const EMPTY_ASSETS = Object.freeze({
  beat02: null,
  beat04: null,
  beat06: null,
  manifest: null,
});

function isBinaryClass(value) {
  return value === 0 || value === 1;
}

function isFiniteCandidateRow(row) {
  if (!Array.isArray(row) || row.length < 4) {
    return false;
  }
  return (
    Number.isFinite(row[0]) &&
    Number.isFinite(row[1]) &&
    Number.isFinite(row[2]) &&
    isBinaryClass(row[3])
  );
}

function computeBoundingMidpoint(rows) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (const [x, y, z] of rows) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z);
    maxZ = Math.max(maxZ, z);
  }
  return {
    midX: (minX + maxX) / 2,
    midY: (minY + maxY) / 2,
    midZ: (minZ + maxZ) / 2,
  };
}

function computeMaxRadius(rows, center) {
  let maxRadius = 0;
  for (const [x, y, z] of rows) {
    const radius = Math.hypot(x - center.midX, y - center.midY, z - center.midZ);
    maxRadius = Math.max(maxRadius, radius);
  }
  return Math.max(maxRadius, 1e-3);
}

function projectCandidatesToStage(rows, center, scale) {
  const positives = [];
  const negatives = [];
  for (const [x, y, z, cls] of rows) {
    const target = cls === 1 ? positives : negatives;
    target.push((x - center.midX) * scale, (z - center.midZ) * scale, -(y - center.midY) * scale);
  }
  return { positives, negatives };
}

/**
 * Normalizes real LUNA16 patient-space (LPS mm) candidate coordinates into an
 * upright isotropic 3D chest cloud fitting within the Beat 02 stage radius.
 *
 * Maps patient `(X, Y, Z)` -> Three.js `(+X, +Z, -Y)` (proper right-handed
 * rotation, det = +1) so the lungs stand upright as the cloud orbits around Y.
 */
export function normalizeCandidateCloud(payload) {
  if (!payload || !Array.isArray(payload.candidates)) {
    return null;
  }
  const validRows = payload.candidates.filter(isFiniteCandidateRow);
  if (validRows.length === 0) {
    return null;
  }

  const center = computeBoundingMidpoint(validRows);
  const scale = HAYSTACK_TARGET_RADIUS / computeMaxRadius(validRows, center);
  const { positives, negatives } = projectCandidatesToStage(validRows, center, scale);
  if (positives.length < 3) {
    return null;
  }

  return {
    negativePositions: new Float32Array(negatives),
    positivePositions: new Float32Array(positives),
    fullCounts: payload.full_scan_counts || null,
    exportedCounts: payload.exported_counts || null,
    seed: payload.seed ?? null,
  };
}

function formatSignedHu(value) {
  const rounded = Math.round(value);
  if (rounded < 0) {
    return `−${Math.abs(rounded).toLocaleString('en-US')}`;
  }
  if (rounded > 0) {
    return `+${rounded.toLocaleString('en-US')}`;
  }
  return '0';
}

function buildBeat02RealFootnote(beat02) {
  const full = beat02.fullCounts;
  const exported = beat02.exportedCounts;
  if (!full || !exported) {
    return 'Shown: one validation scan';
  }
  const candText =
    exported.total < full.total
      ? `${exported.total.toLocaleString('en-US')} of ${full.total.toLocaleString('en-US')} candidates`
      : `${full.total.toLocaleString('en-US')} candidates`;
  return `Shown: one validation scan · ${candText} · ${full.positives.toLocaleString('en-US')} positive`;
}

function buildBeat02MappingSentence(mapping, positivesCount) {
  if (!mapping || !Number.isFinite(mapping.annotations_count)) {
    return '';
  }
  const annCount = mapping.annotations_count.toLocaleString('en-US');
  const unmatched = mapping.unmatched_positives_count ?? 0;
  const isOneToOne =
    mapping.annotations_count === positivesCount &&
    mapping.matched_annotations_count === mapping.annotations_count &&
    mapping.max_positives_per_annotation === 1 &&
    unmatched === 0;
  if (isOneToOne) {
    return ` In <code>annotations.csv</code>, this scan has ${annCount} annotated nodules, and the ${positivesCount.toLocaleString('en-US')} positive candidates map 1-to-1 across them under Δ ≤ diameter / 4 (1 per annotation, 0 unmatched).`;
  }
  return ` In <code>annotations.csv</code>, this scan has ${annCount} annotated nodules (${mapping.matched_annotations_count} matched under Δ ≤ diameter / 4, ${unmatched} unmatched).`;
}

function buildBeat02RealNote(beat02) {
  const full = beat02.fullCounts;
  const exported = beat02.exportedCounts;
  if (!full || !exported) {
    return '<b>Real scan cloud.</b> Renders real candidates_V2.csv coordinates from the pre-registered protagonist validation scan (class = 0 in cyan, class = 1 in amber).';
  }
  const negText =
    exported.negatives < full.negatives
      ? `${exported.negatives.toLocaleString('en-US')} of ${full.negatives.toLocaleString('en-US')} class = 0 sampled (seed ${beat02.seed})`
      : `${full.negatives.toLocaleString('en-US')} class = 0`;
  const mappingSentence = buildBeat02MappingSentence(beat02.annotationMapping, full.positives);
  return (
    `<b>Real scan cloud.</b> Renders the pre-registered protagonist validation scan’s real ` +
    `<code>candidates_V2.csv</code> points in isotropic patient-mm proportions: ` +
    `${full.total.toLocaleString('en-US')} total (${negText} in cyan, ` +
    `${full.positives.toLocaleString('en-US')} class = 1 in amber).${mappingSentence}`
  );
}

function formatHuRangeText(trueHuRange) {
  const [minHu, maxHu] = trueHuRange || [-1000, 1000];
  return `[${formatSignedHu(minHu)}, ${formatSignedHu(maxHu)}] HU`;
}

function buildBeat04RealSubtitle() {
  return 'Out-of-field padding and dense bone are clamped. The lungs keep their contrast.';
}

function buildBeat04RealClipNote(beat04) {
  const rangeText = formatHuRangeText(beat04.trueHuRange);
  return (
    `<b>Clipping</b> <code>ct_a.clip(-1000,1000,ct_a)</code>: clamps this scan’s unclipped ` +
    `${rangeText} range (out-of-field padding below −1,000 HU and dense bone above +1,000 HU) ` +
    `to [−1,000, +1,000] HU — preventing extreme outliers from compressing lung contrast or ` +
    `skewing normalization layers like BatchNorm.`
  );
}

function buildBeat04RealNote(beat04) {
  const rangeText = formatHuRangeText(beat04.trueHuRange);
  const dims = beat04.sliceDims ? `${beat04.sliceDims[0]}×${beat04.sliceDims[1]}` : '512×512';
  const diameterText = Number.isFinite(beat04.diameterMm)
    ? `, annotated ${beat04.diameterMm.toFixed(2)} mm`
    : '';
  const coordText = beat04.realNodule
    ? ` at row ${beat04.realNodule.pixelY}, col ${beat04.realNodule.pixelX}`
    : '';
  return (
    `<i>Real LUNA16 validation-split protagonist axial slice (${dims}${diameterText}${coordText}): ` +
    `unclipped ${rangeText} (out-of-field padding and dense bone) clamped to [−1,000, +1,000] HU.</i> ` +
    `Display calibration caps the brightest ~0.7% of values (dense bone) at about 213/255 to avoid bloom; data is unchanged.`
  );
}

function applyBeat02Notes(beat, assets) {
  if (!assets.beat02) {
    return { ...beat };
  }
  return {
    ...beat,
    footnote: buildBeat02RealFootnote(assets.beat02),
    notes: beat.notes.replace(PROCEDURAL_BEAT02_NOTE, buildBeat02RealNote(assets.beat02)),
  };
}

function applyBeat04Notes(beat, assets) {
  if (!assets.beat04) {
    return { ...beat };
  }
  return {
    ...beat,
    subtitle: buildBeat04RealSubtitle(),
    footnote: '',
    notes: beat.notes
      .replace(PROCEDURAL_BEAT04_CLIP_NOTE, buildBeat04RealClipNote(assets.beat04))
      .replace(PROCEDURAL_BEAT04_NOTE, buildBeat04RealNote(assets.beat04)),
  };
}

function applyBeat06Notes(beat, assets) {
  if (!assets.beat06) {
    return { ...beat };
  }
  return {
    ...beat,
    notes:
      `${beat.notes}<br><b>Real protagonist crop.</b> Glass cube renders 8 evenly spaced ` +
      `axial slices (depth indices 2, 6, 10, 14, 18, 22, 26, 30) from the protagonist ` +
      `nodule’s real <code>(1, 32, 48, 48)</code> patch windowed to <code>[−1000, +1000]</code> HU. ` +
      `The 8 real slices are composited as a maximum intensity projection (MIP), so overlapping slices show their brightest value.`,
  };
}

const BEAT_ADAPTERS = Object.freeze({
  'The Haystack': applyBeat02Notes,
  'Hounsfield Physics': applyBeat04Notes,
  'The Surgical Crop': applyBeat06Notes,
});

/**
 * Returns cloned beat descriptors with Beat 02/04/06 provenance notes and Beat 04's
 * procedural-illustration footnote updated strictly according to which real assets loaded.
 */
export function createBeatsWithStoryAssets(beats, storyAssets) {
  const assets = storyAssets || EMPTY_ASSETS;
  return beats.map((beat) => {
    const adapter = BEAT_ADAPTERS[beat.shortTitle];
    return adapter ? adapter(beat, assets) : { ...beat };
  });
}

async function fetchJsonWithTimeout(url) {
  const response = await fetch(url, {
    signal: AbortSignal.timeout(ASSET_FETCH_TIMEOUT_MS),
  });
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

function imageToCanvasTexture(img) {
  const canvas = createCanvas(img.naturalWidth, img.naturalHeight);
  canvas.getContext('2d').drawImage(img, 0, 0);
  return createCalibratedTexture(canvas);
}

function resolveAtlasGeometry(atlasImg, atlasLayout) {
  const layout = atlasLayout || {};
  const columns = layout.columns || CROP_SLICES;
  const tileWidth = layout.tile_width || Math.floor(atlasImg.naturalWidth / columns);
  const tileHeight = layout.tile_height || atlasImg.naturalHeight;
  return { columns, tileWidth, tileHeight };
}

function isValidAtlasGeometry({ columns, tileWidth, tileHeight }) {
  return columns === CROP_SLICES && tileWidth > 0 && tileHeight > 0;
}

function sliceAtlasIntoTextures(atlasImg, atlasLayout) {
  const geom = resolveAtlasGeometry(atlasImg, atlasLayout);
  if (!isValidAtlasGeometry(geom)) {
    return null;
  }

  const textures = [];
  for (let tileIndex = 0; tileIndex < geom.columns; tileIndex++) {
    const canvas = createCanvas(geom.tileWidth, geom.tileHeight);
    canvas
      .getContext('2d')
      .drawImage(
        atlasImg,
        tileIndex * geom.tileWidth,
        0,
        geom.tileWidth,
        geom.tileHeight,
        0,
        0,
        geom.tileWidth,
        geom.tileHeight,
      );
    textures.push(createCalibratedTexture(canvas, { nearest: true }));
  }
  return textures;
}

function resolveSliceDimensions(protag, img) {
  const shape = protag.slice_shape_rc;
  const hasShape = Array.isArray(shape) && shape.length >= 2 && shape[0] > 0 && shape[1] > 0;
  return {
    height: hasShape ? shape[0] : img.naturalHeight,
    width: hasShape ? shape[1] : img.naturalWidth,
  };
}

function resolveRealNoduleCoords(manifest, img) {
  const protag = manifest ? manifest.protagonist : null;
  const centerIrc = protag ? protag.center_irc : null;
  if (!Array.isArray(centerIrc) || centerIrc.length < 3) {
    return null;
  }
  const { width, height } = resolveSliceDimensions(protag, img);
  return {
    pixelX: Number(centerIrc[2]),
    pixelY: Number(centerIrc[1]),
    width,
    height,
  };
}

function buildEmbeddedSources(embedded) {
  const images = embedded.images || {};
  return {
    manifest: embedded.manifest,
    candidatesData: embedded.candidates || null,
    candidatesUrl: null,
    rawSrc: images.beat04Raw || null,
    clippedSrc: images.beat04Clipped || null,
    atlasSrc: images.beat06Atlas || null,
  };
}

async function fetchHttpSources() {
  try {
    const manifest = await fetchJsonWithTimeout(`${ACT1_ASSETS_BASE}/manifest.json`);
    return {
      manifest,
      candidatesData: null,
      candidatesUrl: `${ACT1_ASSETS_BASE}/beat02_candidates.json`,
      rawSrc: `${ACT1_ASSETS_BASE}/beat04_hu_raw.png`,
      clippedSrc: `${ACT1_ASSETS_BASE}/beat04_hu_clipped.png`,
      atlasSrc: `${ACT1_ASSETS_BASE}/beat06_crop_atlas.png`,
    };
  } catch {
    return null;
  }
}

async function resolveAssetSources() {
  const embedded = globalThis.__EMBEDDED_STORY_ASSETS__;
  if (embedded && embedded.manifest) {
    return buildEmbeddedSources(embedded);
  }
  if (globalThis.location && globalThis.location.protocol === 'file:') {
    return null;
  }
  return fetchHttpSources();
}

async function loadBeat02(sources) {
  const payload = sources.candidatesData
    ? sources.candidatesData
    : sources.candidatesUrl
      ? await fetchJsonWithTimeout(sources.candidatesUrl)
      : null;
  const cloud = normalizeCandidateCloud(payload);
  if (!cloud) {
    return null;
  }
  const protag = sources.manifest.protagonist || {};
  return {
    ...cloud,
    annotationMapping: protag.scan_annotation_mapping || null,
  };
}

async function loadBeat04(sources) {
  if (!sources.rawSrc || !sources.clippedSrc) {
    return null;
  }
  const [rawImg, clippedImg] = await Promise.all([
    loadImageElement(sources.rawSrc),
    loadImageElement(sources.clippedSrc),
  ]);
  const protag = sources.manifest.protagonist || {};
  return {
    rawTexture: imageToCanvasTexture(rawImg),
    clampedTexture: imageToCanvasTexture(clippedImg),
    realNodule: resolveRealNoduleCoords(sources.manifest, clippedImg),
    trueHuRange: Array.isArray(protag.true_hu_range) ? protag.true_hu_range : null,
    diameterMm: Number.isFinite(protag.diameter_mm) ? protag.diameter_mm : null,
    sliceDims: [clippedImg.naturalWidth, clippedImg.naturalHeight],
  };
}

async function loadBeat06(sources) {
  if (!sources.atlasSrc) {
    return null;
  }
  const atlasImg = await loadImageElement(sources.atlasSrc);
  const sliceTextures = sliceAtlasIntoTextures(atlasImg, sources.manifest.atlas_layout);
  return sliceTextures ? { sliceTextures } : null;
}

function settledValue(result) {
  return result.status === 'fulfilled' ? result.value : null;
}

/**
 * Loads Act I real LUNA16 story assets from either the inlined offline bundle or
 * `../presentation/assets/act-1/`. Any missing or failing beat asset returns
 * `null` so the deck falls back cleanly to its procedural representation.
 */
export async function loadAct1Assets() {
  const sources = await resolveAssetSources();
  if (!sources) {
    return EMPTY_ASSETS;
  }
  const [beat02Res, beat04Res, beat06Res] = await Promise.allSettled([
    loadBeat02(sources),
    loadBeat04(sources),
    loadBeat06(sources),
  ]);
  return {
    beat02: settledValue(beat02Res),
    beat04: settledValue(beat04Res),
    beat06: settledValue(beat06Res),
    manifest: sources.manifest,
  };
}
