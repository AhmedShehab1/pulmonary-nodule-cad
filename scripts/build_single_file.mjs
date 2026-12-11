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
  bundledJs,
}) {
  let html = templateHtml;
  html = html.replace(/<link\s+[^>]*fonts\.googleapis\.com[^>]*>\s*/gi, '');
  html = html.replace(/<link\s+[^>]*rel=["']stylesheet["'][^>]*>\s*/gi, '');
  html = html.replace(/<script\s+type=["']importmap["'][^>]*>[\s\S]*?<\/script>\s*/gi, '');
  html = html.replace(/<script\s+type=["']module["'][^>]*src=["'][^"']+["'][^>]*><\/script>\s*/gi, '');

  const combinedCss = escapeInlineTag(`${embeddedFontsCss}\n${appCss}`, 'style');
  const combinedJs = fallbackSnippet ? `${fallbackSnippet}\n${bundledJs}` : bundledJs;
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

  const [bundledJs, embeddedFonts] = await Promise.all([
    bundlePresentationJs(entryJsPath, REPO_ROOT),
    fetchEmbeddedFontsCss(),
  ]);

  const singleFileHtml = assembleSingleFileHtml({
    templateHtml,
    embeddedFontsCss: embeddedFonts.css,
    appCss,
    fallbackSnippet: embeddedFallbacks.scriptSnippet,
    bundledJs,
  });

  fs.mkdirSync(path.dirname(outAbsFile), { recursive: true });
  fs.writeFileSync(outAbsFile, singleFileHtml, 'utf8');

  const sizeBytes = Buffer.byteLength(singleFileHtml, 'utf8');
  const sizeKb = (sizeBytes / 1024).toFixed(1);
  const fallbackKb = (embeddedFallbacks.payloadBytes / 1024).toFixed(1);
  console.log(
    `Built ${path.relative(REPO_ROOT, outAbsFile)} (${sizeKb} KiB, ${sizeBytes} bytes; ` +
      `${embeddedFonts.faceCount} woff2 faces; ${embeddedFallbacks.count} embedded ${embeddedFallbacks.format} fallbacks = +${fallbackKb} KiB)`,
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
