#!/usr/bin/env node
/**
 * Builds a completely self-contained offline single-file HTML presentation
 * (bundled JS including Three.js + addons, inlined CSS, embedded base64 woff2
 * fonts, compressed WebP/JPEG fallback beat images, zero CDN requests) that
 * opens directly via `file://`.
 *
 * Usage:
 *   node scripts/build_single_file [--act act-1-data-refinery] [--out act-1-data-refinery/dist/act-1.html]
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_ACT_DIR = 'act-1-data-refinery';
const DEFAULT_OUT_FILE = 'act-1-data-refinery/dist/act-1.html';

const GOOGLE_FONTS_URL =
  'https://fonts.googleapis.com/css2?family=Inter:wght@400;500&family=JetBrains+Mono&family=Newsreader:ital,wght@0,400;1,400&display=swap';
const CHROME_WOFF2_UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36';
const KEPT_UNICODE_SUBSETS = new Set(['latin', 'latin-ext', 'greek']);
const WEBP_QUALITY = '82';
const MAX_SINGLE_FILE_BYTES = 8_000_000;
const RAW_VOLUME_FILE_PATTERN = /\.(mhd|raw|zraw)$/i;
const IMAGE_MIME_BY_EXT = Object.freeze({
  '.png': 'image/png',
  '.webp': 'image/webp',
});

function parseArgs(argv) {
  const options = { actDir: DEFAULT_ACT_DIR, outFile: DEFAULT_OUT_FILE };
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    if (arg === '--act' && argv[index + 1]) {
      options.actDir = argv[++index];
    } else if (arg === '--out' && argv[index + 1]) {
      options.outFile = argv[++index];
    }
  }
  return options;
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

async function inlineWoff2Block(fontFaceCss) {
  const urlMatch = fontFaceCss.match(/url\((https?:\/\/[^)]+\.woff2)\)/i);
  if (!urlMatch) {
    return fontFaceCss;
  }
  const response = await fetch(urlMatch[1], {
    headers: { 'User-Agent': CHROME_WOFF2_UA },
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch font ${urlMatch[1]}: HTTP ${response.status}`);
  }
  const base64 = Buffer.from(await response.arrayBuffer()).toString('base64');
  return fontFaceCss.replace(urlMatch[1], `data:font/woff2;base64,${base64}`);
}

async function fetchEmbeddedFontsCss() {
  const cssResponse = await fetch(GOOGLE_FONTS_URL, {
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
  const match = path.basename(actDir).match(/^act-(\d+)/i);
  if (!match) {
    return null;
  }
  return path.join(repoRoot, 'presentation', 'assets', `act-${match[1]}`);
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

function embedStoryAssets(actDir, repoRoot) {
  const assetsDir = resolveActAssetsDir(actDir, repoRoot);
  const manifestPath = assetsDir ? path.join(assetsDir, 'manifest.json') : null;
  if (!manifestPath || !fs.existsSync(manifestPath)) {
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

function assembleSingleFileHtml({
  templateHtml,
  embeddedFontsCss,
  appCss,
  fallbackSnippet,
  storyAssetsSnippet,
  bundledJs,
}) {
  let html = templateHtml;
  html = html.replace(/<link\s+[^>]*fonts\.googleapis\.com[^>]*>\s*/gi, '');
  html = html.replace(/<link\s+[^>]*rel=["']stylesheet["'][^>]*>\s*/gi, '');
  html = html.replace(/<script\s+type=["']importmap["'][^>]*>[\s\S]*?<\/script>\s*/gi, '');
  html = html.replace(/<script\s+type=["']module["'][^>]*src=["'][^"']+["'][^>]*><\/script>\s*/gi, '');

  const combinedCss = escapeInlineTag(`${embeddedFontsCss}\n${appCss}`, 'style');
  const preamble = [fallbackSnippet, storyAssetsSnippet].filter(Boolean).join('\n');
  const combinedJs = preamble ? `${preamble}\n${bundledJs}` : bundledJs;
  const safeJs = escapeInlineTag(combinedJs, 'script');

  html = html.replace('</head>', () => `  <style>\n${combinedCss}\n  </style>\n</head>`);
  html = html.replace('</body>', () => `  <script>\n${safeJs}\n  </script>\n</body>`);
  return html;
}

async function main() {
  const { actDir, outFile } = parseArgs(process.argv.slice(2));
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
    fetchEmbeddedFontsCss(),
  ]);

  const singleFileHtml = assembleSingleFileHtml({
    templateHtml,
    embeddedFontsCss: embeddedFonts.css,
    appCss,
    fallbackSnippet: embeddedFallbacks.scriptSnippet,
    storyAssetsSnippet: embeddedStoryAssets.scriptSnippet,
    bundledJs,
  });

  const sizeBytes = Buffer.byteLength(singleFileHtml, 'utf8');
  if (sizeBytes >= MAX_SINGLE_FILE_BYTES) {
    throw new Error(
      `Single-file HTML exceeds 8 MB limit: ${sizeBytes.toLocaleString('en-US')} bytes.`,
    );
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
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
