#!/usr/bin/env node
/**
 * Photographs every beat of the film for the overview grid and for browsers without WebGL 2.
 *
 *   npm run build:story && node scripts/capture_story_stills.mjs && npm run build:story
 *
 * Options: --size 1280x800, --quality 74, --beats 5,12, --out story/stills
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { importPlaywright } from './playwright_loader.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HTML = path.join(ROOT, 'story', 'dist', 'index.html');
const WORKERS = 3;
const EXTRA_SECONDS = 4.5;

function readOptions(argv) {
  const options = { size: '1280x800', quality: '74', beats: '', out: path.join(ROOT, 'story', 'stills') };
  for (let i = 0; i < argv.length; i += 2) {
    options[argv[i].replace(/^--/, '')] = argv[i + 1];
  }
  return options;
}

async function openFilm(browser, size) {
  const [width, height] = size.split('x').map(Number);
  const page = await (await browser.newContext({ viewport: { width, height } })).newPage();
  await page.goto(`${pathToFileURL(HTML).href}?still=1`);
  await page.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 60000 });
  await page.addStyleTag({ content: '#ui, #loading { display: none !important; }' });
  return page;
}

async function photograph(page, index, options) {
  await page.evaluate(([i, extra]) => {
    const beat = window.__film.beats[i];
    window.__film.still(i, beat.stillAt ?? Math.max(beat.move || 0, 3) + (beat.wait || 0) + extra);
  }, [index, EXTRA_SECONDS]);
  await page.waitForTimeout(80);
  const name = String(index + 1).padStart(2, '0');
  const png = path.join(os.tmpdir(), `story-still-${process.pid}-${name}.png`);
  await page.screenshot({ path: png });
  execFileSync('cwebp', ['-quiet', '-q', options.quality, png, '-o', path.join(options.out, `${name}.webp`)]);
  fs.rmSync(png);
}

async function main() {
  const options = readOptions(process.argv.slice(2));
  fs.mkdirSync(options.out, { recursive: true });
  const playwright = await importPlaywright();
  const browser = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu'] });
  const first = await openFilm(browser, options.size);
  const count = await first.evaluate(() => window.__film.beats.length);
  const queue = options.beats ? options.beats.split(',').map((n) => Number(n) - 1) : Array.from({ length: count }, (_, i) => i);
  const work = async (page) => {
    while (queue.length) {
      await photograph(page, queue.shift(), options);
    }
  };
  const others = await Promise.all(Array.from({ length: WORKERS - 1 }, () => openFilm(browser, options.size)));
  await Promise.all([first, ...others].map(work));
  await browser.close();
  const files = fs.readdirSync(options.out).filter((name) => name.endsWith('.webp'));
  const bytes = files.reduce((sum, name) => sum + fs.statSync(path.join(options.out, name)).size, 0);
  console.log(`${files.length} stills, ${(bytes / 1024).toFixed(0)} KiB`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
