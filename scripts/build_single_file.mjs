#!/usr/bin/env node
/**
 * Builds a completely self-contained offline single-file HTML presentation
 * (bundled JS including Three.js + addons, inlined CSS, embedded base64 woff2
 * fonts, compressed WebP/JPEG fallback beat images, zero CDN requests) that
 * opens directly via `file://`. With `--site` it also writes the same page for the web, as a small
 * first file with the fonts and the film beside it.
 *
 * Usage:
 *   node scripts/build_single_file [--act act-1-data-refinery] [--out act-1-data-refinery/dist/act-1.html] [--site folder]
 */

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import * as esbuild from 'esbuild';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_ACT_DIR = 'act-1-data-refinery';
const DEFAULT_OUT_FILE = 'act-1-data-refinery/dist/act-1.html';

const CHROME_WOFF2_UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36';
const KEPT_UNICODE_SUBSETS = new Set(['latin', 'latin-ext', 'greek']);
const WEBP_QUALITY = '82';
const MAX_SINGLE_FILE_BYTES = 8_000_000;
const MAX_STORY_BYTES = 14_000_000; // the film carries a whole CT scan
const SITE_PICTURES = ['preview.jpg', 'icon.png'];
const RAW_VOLUME_FILE_PATTERN = /\.(mhd|raw|zraw)$/i;
const DICOM_UID_PATTERN = /1\.3\.6\.1\.4\.1\.\d+/;
const IMAGE_MIME_BY_EXT = Object.freeze({
  '.png': 'image/png',
  '.webp': 'image/webp',
});

function resolveActNumber(actDir) {
  const match = path.basename(actDir).match(/^act-(\d+)/i);
  return match ? match[1] : null;
}

function readOptions() {
  const { values } = parseArgs({
    options: { act: { type: 'string', default: DEFAULT_ACT_DIR }, out: { type: 'string' }, site: { type: 'string' } },
  });
  const actNum = resolveActNumber(values.act);
  const outFile = values.out || (actNum ? `${values.act}/dist/act-${actNum}.html` : DEFAULT_OUT_FILE);
  return { actDir: values.act, outFile, siteDir: values.site };
}

function createThreeAddonsPlugin(repoRoot) {
  const jsmRoot = path.join(repoRoot, 'node_modules', 'three', 'examples', 'jsm');
  return {
    name: 'resolve-three-addons',
    setup(build) {
      build.onResolve({ filter: /^three\/addons\// }, (args) => ({
        path: path.join(jsmRoot, args.path.slice('three/addons/'.length)),
      }));
    },
  };
}

async function bundlePresentationJs(entryPoint, repoRoot) {
  const result = await esbuild.build({
    entryPoints: [entryPoint],
    bundle: true,
    write: false,
    format: 'iife',
    platform: 'browser',
    target: ['es2022'],
    minify: true,
    legalComments: 'none',
    plugins: [createThreeAddonsPlugin(repoRoot)],
  });
  return result.outputFiles[0].text;
}

function extractFontFaceBlocks(cssText) {
  const blockPattern = /(?:\/\*\s*([a-z0-9-]+)\s*\*\/\s*)?(@font-face\s*\{[^}]+\})/gi;
  const blocks = [];
  for (const match of cssText.matchAll(blockPattern)) {
    const subset = match[1] ? match[1].toLowerCase() : null;
    if (!subset || KEPT_UNICODE_SUBSETS.has(subset)) {
      blocks.push({ subset: subset || 'all', block: match[2] });
    }
  }
  return blocks;
}

/** Takes any address: Google usually names a `.woff2` file, but in some builds `/l/font?kit=` for the same font. */
async function inlineWoff2Block(fontFaceCss) {
  const url = fontFaceCss.match(/url\((https?:\/\/[^)]+)\)/i)?.[1];
  if (!url) {
    throw new Error(`No font address in ${fontFaceCss}`);
  }
  const response = await fetch(url, {
    headers: { 'User-Agent': CHROME_WOFF2_UA },
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch font ${url}: HTTP ${response.status}`);
  }
  const font = Buffer.from(await response.arrayBuffer());
  if (font.toString('latin1', 0, 4) !== 'wOF2') {
    throw new Error(`Not a woff2 font: ${url}`);
  }
  return fontFaceCss.replace(url, `data:font/woff2;base64,${font.toString('base64')}`);
}

function readFontsUrl(templateHtml) {
  const match = templateHtml.match(/href="(https:\/\/fonts\.googleapis\.com[^"]+)"/i);
  if (!match) {
    throw new Error('index.html has no Google Fonts stylesheet link');
  }
  return match[1].replaceAll('&amp;', '&');
}

async function fetchEmbeddedFontsCss(fontsUrl) {
  const cssResponse = await fetch(fontsUrl, {
    headers: { 'User-Agent': CHROME_WOFF2_UA },
  });
  if (!cssResponse.ok) {
    throw new Error(`Failed to fetch Google Fonts CSS: HTTP ${cssResponse.status}`);
  }
  const rawCss = await cssResponse.text();
  const keptBlocks = extractFontFaceBlocks(rawCss);
  const inlinedBlocks = await Promise.all(
    keptBlocks.map((entry) => inlineWoff2Block(entry.block)),
  );
  return {
    css: inlinedBlocks.join('\n'),
    faceCount: inlinedBlocks.length,
  };
}

function compressFallbackImage(pngPath) {
  try {
    const webp = execFileSync('cwebp', ['-q', WEBP_QUALITY, '-quiet', pngPath, '-o', '-'], {
      maxBuffer: 16 * 1024 * 1024,
    });
    return { mime: 'image/webp', buffer: webp };
  } catch {
    const jpeg = execFileSync(
      'ffmpeg',
      ['-v', 'error', '-i', pngPath, '-q:v', '4', '-f', 'mjpeg', 'pipe:1'],
      { maxBuffer: 16 * 1024 * 1024 },
    );
    return { mime: 'image/jpeg', buffer: jpeg };
  }
}

function embedFallbackImages(actAbsDir) {
  const fallbackDir = path.join(actAbsDir, 'fallback');
  if (!fs.existsSync(fallbackDir)) {
    return { scriptSnippet: '', count: 0, payloadBytes: 0, format: 'none' };
  }
  const pngFiles = fs
    .readdirSync(fallbackDir)
    .filter((name) => /^beat-\d+\.png$/i.test(name))
    .sort();
  if (pngFiles.length === 0) {
    return { scriptSnippet: '', count: 0, payloadBytes: 0, format: 'none' };
  }

  const imageMap = {};
  let detectedMime = 'image/webp';
  for (const filename of pngFiles) {
    const beatNum = filename.match(/^beat-(\d+)\.png$/i)[1];
    const { mime, buffer } = compressFallbackImage(path.join(fallbackDir, filename));
    detectedMime = mime;
    imageMap[beatNum] = `data:${mime};base64,${buffer.toString('base64')}`;
  }
  const scriptSnippet = `window.__EMBEDDED_FALLBACK_IMAGES__=${JSON.stringify(imageMap)};`;
  return {
    scriptSnippet,
    count: pngFiles.length,
    payloadBytes: Buffer.byteLength(scriptSnippet, 'utf8'),
    format: detectedMime,
  };
}

function resolveActAssetsDir(actDir, repoRoot) {
  const actNum = resolveActNumber(actDir);
  return actNum ? path.join(repoRoot, 'presentation', 'assets', `act-${actNum}`) : null;
}

function loadAct2RunsMap(runsDir, runsIndex) {
  const runs = {};
  for (const entry of runsIndex.runs || []) {
    const runDir = path.join(runsDir, entry.run_name);
    runs[entry.run_name] = {
      run_summary: readOptionalJson(path.join(runDir, 'run_summary.json')),
      eval_val: readOptionalJson(path.join(runDir, 'eval_val.json')),
      eval_test: readOptionalJson(path.join(runDir, 'eval_test.json')),
    };
  }
  return runs;
}

function loadAct2CurvesMap(curvesDir, curvesIndex) {
  const curves = {};
  if (!curvesIndex) {
    return curves;
  }
  for (const entry of curvesIndex.runs || []) {
    curves[entry.run_name] = readOptionalJson(path.join(curvesDir, entry.file));
  }
  return curves;
}

function embedAct2Assets(assetsDir) {
  const runsDir = path.join(assetsDir, 'runs');
  const curvesDir = path.join(assetsDir, 'curves');
  const cropsDir = path.join(assetsDir, 'crops');
  const runsIndex = readOptionalJson(path.join(runsDir, 'index.json'));
  const cropsMeta = readOptionalJson(path.join(cropsDir, 'act2_crops.json'));
  if (!runsIndex || !cropsMeta) {
    return { scriptSnippet: '', count: 0, payloadBytes: 0 };
  }

  const curvesIndex = readOptionalJson(path.join(curvesDir, 'index.json'));
  const runs = loadAct2RunsMap(runsDir, runsIndex);
  const curves = loadAct2CurvesMap(curvesDir, curvesIndex);
  const cropImages = {
    protagAtlas: encodeImageDataUri(path.join(cropsDir, cropsMeta.protagonist.atlas_file)),
    protagCenter: encodeImageDataUri(path.join(cropsDir, cropsMeta.protagonist.center_file)),
    failureAtlas: encodeImageDataUri(path.join(cropsDir, cropsMeta.failure_case.atlas_file)),
    failureCenter: encodeImageDataUri(path.join(cropsDir, cropsMeta.failure_case.center_file)),
  };

  const payload = { runsIndex, runs, curvesIndex, curves, cropsMeta, cropImages };
  const scriptSnippet = `window.__EMBEDDED_ACT2_ASSETS__=${JSON.stringify(payload)};`;
  const count =
    Object.keys(runs).length +
    Object.keys(curves).length +
    Object.values(cropImages).filter((uri) => typeof uri === 'string').length;
  return {
    scriptSnippet,
    count,
    payloadBytes: Buffer.byteLength(scriptSnippet, 'utf8'),
  };
}

function extractManifestUids(manifest) {
  if (!manifest) {
    return [];
  }
  return [manifest.protagonist?.series_uid, manifest.failure_case?.series_uid]
    .filter(Boolean)
    .map(String);
}

function collectKnownSeriesUids(repoRoot) {
  const manifestPaths = [
    path.join(repoRoot, 'presentation', 'assets', 'act-1', 'manifest.json'),
    path.join(repoRoot, 'presentation', 'assets', 'act-2', 'crops', 'manifest.json'),
  ];
  const uids = manifestPaths.flatMap((filePath) => extractManifestUids(readOptionalJson(filePath)));
  return [...new Set(uids)];
}

function assertNoSeriesUidLeak(htmlText, repoRoot) {
  for (const uid of collectKnownSeriesUids(repoRoot)) {
    if (htmlText.includes(uid)) {
      throw new Error('Refusing to emit single-file HTML containing a raw series_uid.');
    }
  }
  if (DICOM_UID_PATTERN.test(htmlText)) {
    throw new Error('Refusing to emit single-file HTML containing a DICOM UID pattern.');
  }
}

function sanitizeManifestForEmbed(manifest) {
  const sanitized = structuredClone(manifest);
  if (sanitized.protagonist) {
    delete sanitized.protagonist.series_uid;
  }
  if (sanitized.data_files) {
    delete sanitized.data_files.mhd_file;
    delete sanitized.data_files.raw_file;
  }
  if (Array.isArray(sanitized.assets)) {
    sanitized.assets = sanitized.assets.map((entry) => {
      const cleaned = { ...entry };
      delete cleaned.series_uid;
      if (Array.isArray(cleaned.data_files)) {
        cleaned.data_files = cleaned.data_files.filter((name) => !RAW_VOLUME_FILE_PATTERN.test(name));
      }
      return cleaned;
    });
  }
  return sanitized;
}

function encodeImageDataUri(filePath) {
  if (!fs.existsSync(filePath)) {
    return null;
  }
  const ext = path.extname(filePath).toLowerCase();
  const mime = IMAGE_MIME_BY_EXT[ext] || 'image/png';
  const base64 = fs.readFileSync(filePath).toString('base64');
  return `data:${mime};base64,${base64}`;
}

function readOptionalJson(filePath) {
  if (!fs.existsSync(filePath)) {
    return null;
  }
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

/** Embeds every file listed in `<deck>/assets.json`; a missing file stops the build. */
function embedListedAssets(listPath, repoRoot) {
  const list = JSON.parse(fs.readFileSync(listPath, 'utf8'));
  const mapValues = (entries, read) =>
    Object.fromEntries(Object.entries(entries).map(([key, file]) => [key, read(path.join(repoRoot, file))]));
  const payload = {
    json: mapValues(list.json, (file) => JSON.parse(fs.readFileSync(file, 'utf8'))),
    images: mapValues(list.images, (file) => {
      const uri = encodeImageDataUri(file);
      if (!uri) {
        throw new Error(`Missing image: ${file}`);
      }
      return uri;
    }),
  };
  const stillsDir = path.join(path.dirname(listPath), 'stills');
  if (fs.existsSync(stillsDir)) {
    const names = fs.readdirSync(stillsDir).filter((name) => name.endsWith('.webp')).sort();
    payload.stills = Object.fromEntries(names.map((name) => [path.basename(name, '.webp'), encodeImageDataUri(path.join(stillsDir, name))]));
  }
  const scriptSnippet = `window.__EMBEDDED_STORY__=${JSON.stringify(payload)};`;
  return {
    scriptSnippet,
    count: Object.keys(payload.json).length + Object.keys(payload.images).length,
    payloadBytes: Buffer.byteLength(scriptSnippet, 'utf8'),
  };
}

function embedStoryAssets(actDir, repoRoot) {
  const listPath = path.join(repoRoot, actDir, 'assets.json');
  if (fs.existsSync(listPath)) {
    return embedListedAssets(listPath, repoRoot);
  }
  const actNum = resolveActNumber(actDir);
  const assetsDir = resolveActAssetsDir(actDir, repoRoot);
  if (!assetsDir) {
    return { scriptSnippet: '', count: 0, payloadBytes: 0 };
  }
  if (actNum === '2') {
    return embedAct2Assets(assetsDir);
  }
  const manifestPath = path.join(assetsDir, 'manifest.json');
  if (!fs.existsSync(manifestPath)) {
    return { scriptSnippet: '', count: 0, payloadBytes: 0 };
  }

  const rawManifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const manifest = sanitizeManifestForEmbed(rawManifest);
  const candidates = readOptionalJson(path.join(assetsDir, 'beat02_candidates.json'));
  const images = {
    beat04Raw: encodeImageDataUri(path.join(assetsDir, 'beat04_hu_raw.png')),
    beat04Clipped: encodeImageDataUri(path.join(assetsDir, 'beat04_hu_clipped.png')),
    beat06Atlas: encodeImageDataUri(path.join(assetsDir, 'beat06_crop_atlas.png')),
  };

  const count =
    (candidates ? 1 : 0) + Object.values(images).filter((uri) => typeof uri === 'string').length;
  const payload = { manifest, candidates, images };
  const scriptSnippet = `window.__EMBEDDED_STORY_ASSETS__=${JSON.stringify(payload)};`;
  return {
    scriptSnippet,
    count,
    payloadBytes: Buffer.byteLength(scriptSnippet, 'utf8'),
  };
}

function readInlinedStylesheets(html, actAbsDir) {
  const linkPattern = /<link\s+[^>]*rel=["']stylesheet["'][^>]*href=["']([^"']+)["'][^>]*>/gi;
  const chunks = [];
  for (const match of html.matchAll(linkPattern)) {
    const href = match[1];
    if (/^https?:\/\//i.test(href)) {
      continue;
    }
    const cssPath = path.resolve(actAbsDir, href);
    chunks.push(fs.readFileSync(cssPath, 'utf8'));
  }
  return chunks.join('\n');
}

function escapeInlineTag(text, tagName) {
  const pattern = new RegExp(`</${tagName}`, 'gi');
  return text.replace(pattern, `<\\/${tagName}`);
}

/** Drops the links that only work in the repository and puts `styles` and `script` in their place. */
function fillTemplate(templateHtml, { styles, script }) {
  return templateHtml
    .replace(/<link\s+[^>]*fonts\.googleapis\.com[^>]*>\s*/gi, '')
    .replace(/<link\s+[^>]*rel=["']stylesheet["'][^>]*>\s*/gi, '')
    .replace(/<script\s+type=["']importmap["'][^>]*>[\s\S]*?<\/script>\s*/gi, '')
    .replace(/<script\s+type=["']module["'][^>]*src=["'][^"']+["'][^>]*><\/script>\s*/gi, '')
    .replace('</head>', () => `  ${styles}\n</head>`)
    .replace('</body>', () => `  ${script}\n</body>`);
}

function assembleSingleFileHtml({ templateHtml, fontsCss, appCss, filmJs }, actAbsDir) {
  const html = fillTemplate(templateHtml, {
    styles: `<style>\n${escapeInlineTag(`${fontsCss}\n${appCss}`, 'style')}\n  </style>`,
    script: `<script>\n${escapeInlineTag(filmJs, 'script')}\n  </script>`,
  });
  return html.replace(/(<link rel="icon" href=")([^"]+)/, (_, start, file) => start + encodeImageDataUri(path.join(actAbsDir, file)));
}

/** The address changes with the content, so a new page never gets an old film from the browser's cache. */
function versioned(name, text) {
  return `./${name}?${createHash('sha256').update(text).digest('hex').slice(0, 10)}`;
}

/**
 * The page for the web. LinkedIn refuses pages above 3 MB and WhatsApp wants the whole head in the
 * first 300 KB, so fonts and film get files of their own. They come last: the loading screen is
 * then there at once, also on a slow connection.
 */
function assembleSite({ templateHtml, fontsCss, appCss, filmJs }) {
  const html = fillTemplate(templateHtml, {
    styles: `<style>\n${escapeInlineTag(appCss, 'style')}\n  </style>`,
    script: `<link rel="stylesheet" href="${versioned('fonts.css', fontsCss)}">\n  <script src="${versioned('film.js', filmJs)}"></script>`,
  });
  return { 'index.html': html, 'fonts.css': fontsCss, 'film.js': filmJs };
}

function writeSite(siteAbsDir, files, actAbsDir) {
  fs.mkdirSync(siteAbsDir, { recursive: true });
  Object.entries(files).forEach(([name, text]) => {
    assertNoSeriesUidLeak(text, REPO_ROOT);
    fs.writeFileSync(path.join(siteAbsDir, name), text, 'utf8');
  });
  SITE_PICTURES.forEach((name) => fs.copyFileSync(path.join(actAbsDir, name), path.join(siteAbsDir, name)));
  console.log(`Built ${path.relative(REPO_ROOT, siteAbsDir)} for the web (first file ${(Buffer.byteLength(files['index.html']) / 1024).toFixed(1)} KiB)`);
}

async function main() {
  const { actDir, outFile, siteDir } = readOptions();
  const actAbsDir = path.resolve(REPO_ROOT, actDir);
  const outAbsFile = path.resolve(REPO_ROOT, outFile);
  const indexHtmlPath = path.join(actAbsDir, 'index.html');
  const entryJsPath = path.join(actAbsDir, 'src', 'main.js');

  const templateHtml = fs.readFileSync(indexHtmlPath, 'utf8');
  const appCss = readInlinedStylesheets(templateHtml, actAbsDir);
  const embeddedFallbacks = embedFallbackImages(actAbsDir);
  const embeddedStoryAssets = embedStoryAssets(actDir, REPO_ROOT);

  const [bundledJs, embeddedFonts] = await Promise.all([
    bundlePresentationJs(entryJsPath, REPO_ROOT),
    fetchEmbeddedFontsCss(readFontsUrl(templateHtml)),
  ]);

  const parts = {
    templateHtml,
    fontsCss: embeddedFonts.css,
    appCss,
    filmJs: [embeddedFallbacks.scriptSnippet, embeddedStoryAssets.scriptSnippet, bundledJs].filter(Boolean).join('\n'),
  };
  const singleFileHtml = assembleSingleFileHtml(parts, actAbsDir);

  assertNoSeriesUidLeak(singleFileHtml, REPO_ROOT);

  const sizeBytes = Buffer.byteLength(singleFileHtml, 'utf8');
  const limit = path.basename(actDir) === 'story' ? MAX_STORY_BYTES : MAX_SINGLE_FILE_BYTES;
  if (sizeBytes >= limit) {
    throw new Error(`Single-file HTML exceeds its limit of ${limit / 1e6} MB: ${sizeBytes.toLocaleString('en-US')} bytes.`);
  }

  fs.mkdirSync(path.dirname(outAbsFile), { recursive: true });
  fs.writeFileSync(outAbsFile, singleFileHtml, 'utf8');

  const sizeKb = (sizeBytes / 1024).toFixed(1);
  const fallbackKb = (embeddedFallbacks.payloadBytes / 1024).toFixed(1);
  const storyKb = (embeddedStoryAssets.payloadBytes / 1024).toFixed(1);
  console.log(
    `Built ${path.relative(REPO_ROOT, outAbsFile)} (${sizeKb} KiB, ${sizeBytes} bytes; ` +
      `${embeddedFonts.faceCount} woff2 faces; ${embeddedFallbacks.count} embedded ${embeddedFallbacks.format} fallbacks = +${fallbackKb} KiB; ` +
      `${embeddedStoryAssets.count} embedded story assets = +${storyKb} KiB)`,
  );
  if (siteDir) {
    writeSite(path.resolve(REPO_ROOT, siteDir), assembleSite(parts), actAbsDir);
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
