#!/usr/bin/env node
/**
 * Dev-only frame capture for an offline single-file act bundle.
 *
 * Modes:
 *   --mode fallback  canvas-only frames (toast, text scrim, footnote hidden) for
 *                    `<act>/fallback/beat-NN.png`
 *   --mode review    full-page frames with the text overlay but without the toast
 *
 * Usage:
 *   node scripts/capture_act_frames.mjs --html act-2-verdict/dist/act-2.html \
 *     --out act-2-verdict/fallback --mode fallback [--beats 2,5,6,7] [--size 1920x1080] \
 *     [--settle-ms 1800] [--dpr 1] [--no-webgl]
 *
 * `--dpr 2` renders like a Retina MacBook screen (screenshots are then
 * 2× the viewport in pixels). Act II fallbacks are captured at
 * `--size 1512x982 --dpr 2` to match the 16:10 MacBook presentation screen.
 *
 * Frames are captured with `prefers-reduced-motion: reduce` so camera orbit and
 * drift are disabled and every tween has reached its resting state.
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { importPlaywright } from './playwright_loader.mjs';

const HIDE_CSS = {
  fallback: '#toast, #txt, #f, #notes, #fallback-nav, #track { visibility: hidden !important; }',
  review: '#toast { visibility: hidden !important; }',
};

const DEFAULTS = Object.freeze({
  mode: 'review',
  size: '1920x1080',
  settleMs: 1800,
  dpr: 1,
  webgl: true,
  beats: null,
});

const FLAG_HANDLERS = {
  '--html': (opts, value) => ({ ...opts, html: value }),
  '--out': (opts, value) => ({ ...opts, out: value }),
  '--mode': (opts, value) => ({ ...opts, mode: value }),
  '--size': (opts, value) => ({ ...opts, size: value }),
  '--settle-ms': (opts, value) => ({ ...opts, settleMs: Number(value) }),
  '--dpr': (opts, value) => ({ ...opts, dpr: Number(value) }),
  '--beats': (opts, value) => ({ ...opts, beats: value.split(',').map(Number) }),
};

function parseArgs(argv) {
  let opts = { ...DEFAULTS };
  for (let idx = 0; idx < argv.length; idx++) {
    const flag = argv[idx];
    if (flag === '--no-webgl') {
      opts = { ...opts, webgl: false };
      continue;
    }
    const handler = FLAG_HANDLERS[flag];
    if (!handler) {
      throw new Error(`Unknown flag: ${flag}`);
    }
    idx += 1;
    opts = handler(opts, argv[idx]);
  }
  assertRequiredOptions(opts);
  return opts;
}

function assertRequiredOptions(opts) {
  const missingPaths = [opts.html, opts.out].some((value) => !value);
  if (missingPaths || !HIDE_CSS[opts.mode]) {
    throw new Error('Required: --html <file> --out <dir> [--mode fallback|review]');
  }
}

async function countBeats(page, href) {
  await page.goto(`${href}?beat=1`, { waitUntil: 'load' });
  await page.waitForSelector('#grid button', { state: 'attached', timeout: 10000 });
  return page.locator('#grid button').count();
}

async function captureBeat(page, href, beatNum, opts) {
  await page.goto(`${href}?beat=${beatNum}`, { waitUntil: 'load' });
  await page.addStyleTag({ content: HIDE_CSS[opts.mode] });
  await page.waitForFunction(
    () => {
      const heading = document.getElementById('h')?.textContent?.trim();
      return Boolean(heading) && getComputedStyle(document.getElementById('txt')).opacity === '1';
    },
    { timeout: 10000 },
  );
  await page.waitForTimeout(opts.settleMs);
  const file = path.join(opts.out, `beat-${String(beatNum).padStart(2, '0')}.png`);
  await page.screenshot({ path: file });
  return file;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const [width, height] = opts.size.split('x').map(Number);
  fs.mkdirSync(opts.out, { recursive: true });

  const playwright = await importPlaywright();
  const launchArgs = opts.webgl ? [] : ['--disable-webgl', '--disable-3d-apis'];
  const browser = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: launchArgs });
  const context = await browser.newContext({
    viewport: { width, height },
    deviceScaleFactor: opts.dpr,
    reducedMotion: 'reduce',
  });
  const page = await context.newPage();
  await page.route(/^https?:/, (route) => route.abort());

  const href = pathToFileURL(path.resolve(opts.html)).href;
  const beats = opts.beats || Array.from({ length: await countBeats(page, href) }, (_, idx) => idx + 1);
  for (const beatNum of beats) {
    console.log(await captureBeat(page, href, beatNum, opts));
  }
  await browser.close();
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
