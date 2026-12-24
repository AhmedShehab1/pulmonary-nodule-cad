/**
 * Checks the built story deck (`npm run build:story` first): every scene renders without errors
 * at the sizes we present at, text never collides or overflows, headline numbers equal their
 * source files, and no scan identifier is shipped.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { importPlaywright } from './playwright_loader.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HTML = path.join(ROOT, 'story', 'dist', 'index.html');
const HREF = pathToFileURL(HTML).href;
const SIZES = [[1512, 982], [1440, 900], [1512, 860], [1920, 1080], [1280, 720], [390, 844]];
const LIST = JSON.parse(fs.readFileSync(path.join(ROOT, 'story', 'assets.json'), 'utf8'));
const readJson = (key) => JSON.parse(fs.readFileSync(path.join(ROOT, LIST.json[key]), 'utf8'));

let browser;
before(async () => {
  const playwright = await importPlaywright();
  browser = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu'] });
});
after(() => browser.close());

async function openDeck([width, height], errors) {
  const context = await browser.newContext({ viewport: { width, height }, reducedMotion: 'reduce' });
  const page = await context.newPage();
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  await page.route(/^https?:/, (route) => {
    errors.push(`network request: ${route.request().url()}`);
    return route.abort();
  });
  await page.goto(HREF);
  await page.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 30000 });
  return page;
}

function readScene() {
  const box = (id) => document.getElementById(id).getBoundingClientRect();
  const text = (id) => document.getElementById(id).innerText;
  const last = [...document.querySelectorAll('#txt > *')].filter((el) => el.innerText.trim()).pop();
  return {
    all: ['h', 's', 'm', 'f', 'nt'].map((id) => document.getElementById(id).textContent).join(' '),
    headline: text('h'),
    subtitle: text('s'),
    textBottom: last.getBoundingClientRect().bottom,
    trackTop: box('track').top,
    textRight: Math.max(...[...document.querySelectorAll('#txt > *')].map((el) => el.getBoundingClientRect().right)),
    pageOverflow: document.documentElement.scrollWidth - window.innerWidth,
  };
}

async function readAllScenes(page) {
  const total = await page.locator('#grid button').count();
  const scenes = [];
  for (let i = 0; i < total; i++) {
    await page.waitForFunction(
      (n) => document.getElementById('ct').textContent.startsWith(String(n).padStart(2, '0'))
        && getComputedStyle(document.getElementById('txt')).opacity === '1',
      i + 1,
    );
    scenes.push(await page.evaluate(readScene));
    await page.keyboard.press('ArrowRight');
  }
  return scenes;
}

for (const size of SIZES) {
  test(`every scene is clean at ${size.join(' x ')}`, { concurrency: true }, async () => {
    const errors = [];
    const page = await openDeck(size, errors);
    const scenes = await readAllScenes(page);
    assert.deepEqual(errors, []);
    scenes.forEach((scene, i) => {
      const where = `scene ${i + 1} (${scene.headline})`;
      assert.doesNotMatch(scene.all, /undefined|NaN|null|\[object/, where);
      assert.ok(scene.textBottom <= scene.trackTop - 4, `${where}: text runs into the chapter bar`);
      assert.ok(scene.pageOverflow <= 0, `${where}: page scrolls sideways`);
      assert.ok(scene.textRight <= (size[0] / size[1] < 1.1 ? size[0] : size[0] * 0.36), `${where}: text runs into the picture`);
    });
    await page.context().close();
  });
}

test('headline numbers equal their source files', async () => {
  const page = await openDeck(SIZES[0], []);
  const scenes = await readAllScenes(page);
  const all = scenes.map((scene) => scene.all.replaceAll('\u00a0', ' ')).join('\n');
  const judge = readJson('evalTest').at_chosen_threshold;
  const joined = readJson('joinedTest').headline;
  const cache = readJson('cache').speedups.uncached_shuffled_vs_warm;
  const expected = [
    readJson('scan').voxels_total.toLocaleString('en-US'),
    `The locked test: ${judge.nodules.found} of ${judge.nodules.total}`,
    `From raw scan to answer: ${joined.nodules.found} of ${joined.nodules.total}`,
    `${joined.fp_per_scan.toFixed(1)} false alarms per scan`,
    `${Math.round(cache)} times faster`,
    'Research prototype, not a diagnostic tool.',
  ];
  expected.forEach((fragment) => assert.ok(all.includes(fragment), `missing on screen: ${fragment}`));
  await page.context().close();
});

test('the built file ships no scan identifier and works without WebGL', async () => {
  assert.doesNotMatch(fs.readFileSync(HTML, 'utf8'), /1\.3\.6\.1\.4\.1\.\d+/);
  const playwright = await importPlaywright();
  const plain = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: ['--disable-webgl', '--disable-3d-apis'] });
  const page = await plain.newPage();
  await page.goto(HREF);
  await page.waitForSelector('#fallback-img');
  const loaded = await page.waitForFunction(() => document.getElementById('fallback-img').naturalWidth > 0, null, { timeout: 10000 });
  assert.ok(loaded);
  await plain.close();
});
