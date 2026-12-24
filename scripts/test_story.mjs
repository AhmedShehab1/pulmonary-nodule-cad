/**
 * Checks the built story deck (`npm run build:story` first): every beat draws without errors at
 * the sizes we present at, no text runs off the screen, every proof page opens, headline numbers
 * equal their source files, and no scan identifier is shipped.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createQuality } from '../story/src/film/quality.js';
import { importPlaywright } from './playwright_loader.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HTML = path.join(ROOT, 'story', 'dist', 'index.html');
const HREF = pathToFileURL(HTML).href;
const SITE = path.join(ROOT, 'story', 'dist', 'site');
const SITE_HREF = pathToFileURL(path.join(SITE, 'index.html')).href;
const LINKEDIN_PAGE_BYTES = 3_145_728; // the maximum its Post Inspector names when it refuses a page
const WHATSAPP_BYTES = 300_000; // the whole head has to come before this, and larger pictures may be left out
const SIZES = [[1512, 982], [1440, 900], [1512, 860], [1920, 1080], [1280, 720], [390, 844]];
const LIST = JSON.parse(fs.readFileSync(path.join(ROOT, 'story', 'assets.json'), 'utf8'));
const readJson = (key) => JSON.parse(fs.readFileSync(path.join(ROOT, LIST.json[key]), 'utf8'));

let browser;
before(async () => {
  const playwright = await importPlaywright();
  browser = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu'] });
});
after(() => browser.close());

async function openDeck([width, height], errors, query = '?still=1', href = HREF) {
  const context = await browser.newContext({ viewport: { width, height } });
  const page = await context.newPage();
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  await page.route(/^https?:/, (route) => {
    errors.push(`network request: ${route.request().url()}`);
    return route.abort();
  });
  await page.goto(href + query);
  await page.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 60000 });
  return page;
}

/** Runs in the page: draws one settled beat and measures its words. */
function inspectBeat(index) {
  const { beats, still } = window.__film;
  still(index, 20);
  const box = document.querySelector('.film-text').getBoundingClientRect();
  const clear = (el) => el.getBoundingClientRect();
  const [title, caption] = ['.film-title', '.film-caption'].map((s) => clear(document.querySelector(s)));
  const beat = beats[index];
  return {
    title: beat.title,
    words: [beat.title, beat.caption, beat.notes, beat.credits || ''].join(' '),
    left: box.left, top: Math.min(title.top, box.top), right: Math.max(title.right, caption.right), bottom: Math.max(title.bottom, caption.bottom),
    hasNotes: Boolean(beat.notes),
    glError: document.getElementById('stage').getContext('webgl2').getError(),
  };
}

function inspectProof(id) {
  const { proof } = window.__film;
  proof.open([id]);
  proof.frame(performance.now() + 60000);
  const text = document.querySelector('.proof-text');
  const report = { id, words: `${text.innerText} ${proof.notes()}`, overflow: text.scrollHeight - text.clientHeight };
  proof.close();
  return report;
}

/** Plays `seconds` on a display that refreshes every `display` ms while a full picture takes `full` ms to draw. */
function play({ display, full, seconds }) {
  const quality = createQuality(() => {});
  let [drawing, unseen] = [true, 0];
  for (let clock = 0; clock < seconds * 1000;) {
    const cost = drawing ? full * quality.scale() ** 2 : 0;
    const ms = display * Math.max(1, Math.ceil(cost / display));
    drawing = quality.watch(ms);
    unseen += drawing ? 0 : ms;
    clock += ms;
  }
  return { scale: quality.scale(), unseen };
}

test('a slow computer gets a lower resolution', () => {
  assert.ok(play({ display: 16.7, full: 40, seconds: 20 }).scale < 0.7);
  assert.ok(play({ display: 33.3, full: 90, seconds: 30 }).scale < 0.7, 'also on a 30 Hz display');
});

test('a 30 Hz projector and a fast computer keep the full resolution', () => {
  const projector = play({ display: 33.3, full: 9, seconds: 60 });
  assert.equal(projector.scale, 1);
  assert.ok(projector.unseen < 400, `the picture stood still for ${projector.unseen} ms`);
  [6.9, 8.3, 16.7].forEach((display) => assert.deepEqual(play({ display, full: 5, seconds: 20 }), { scale: 1, unseen: 0 }));
});

for (const size of SIZES) {
  test(`every beat and proof page is clean at ${size.join(' x ')}`, async () => {
    const errors = [];
    const page = await openDeck(size, errors);
    const count = await page.evaluate(() => window.__film.beats.length);
    for (let i = 0; i < count; i++) {
      const beat = await page.evaluate(inspectBeat, i);
      const where = `beat ${i + 1} (${beat.title})`;
      assert.doesNotMatch(beat.words, /undefined|NaN|null|\[object/, where);
      assert.ok(beat.hasNotes, `${where}: no speaker notes`);
      assert.equal(beat.glError, 0, `${where}: WebGL error`);
      assert.ok(beat.left >= 0 && beat.right <= size[0] + 1, `${where}: text leaves the screen sideways`);
      assert.ok(beat.top >= 0 && beat.bottom <= size[1] + 1, `${where}: text leaves the screen`);
    }
    for (const id of await page.evaluate(() => window.__film.proof.ids)) {
      const proof = await page.evaluate(inspectProof, id);
      assert.doesNotMatch(proof.words, /undefined|NaN|null|\[object/, `proof ${id}`);
      if (size[0] > size[1]) {
        assert.ok(proof.overflow <= 2, `proof ${id}: text is cut off by ${proof.overflow} px`);
      }
    }
    assert.deepEqual(errors, []);
    await page.context().close();
  });
}

test('every proof a beat asks for exists, and every proof is used', async () => {
  const page = await openDeck(SIZES[0], []);
  const { asked, ids } = await page.evaluate(() => ({ asked: window.__film.beats.flatMap((beat) => beat.proof || []), ids: window.__film.proof.ids }));
  assert.deepEqual([...new Set(asked)].sort(), [...ids].sort());
  await page.context().close();
});

test('headline numbers equal their source files', async () => {
  const page = await openDeck(SIZES[0], []);
  const all = await page.evaluate(() => window.__film.beats.map((beat) => `${beat.title} ${beat.caption}`).join('\n'));
  const judge = readJson('evalTest').at_chosen_threshold;
  const joined = readJson('joinedTest');
  const expected = [
    `${readJson('evalTrap').at_threshold_0_5.accuracy_trap_context.accuracy_pct.toFixed(2)}%`,
    `${judge.nodules.found} of ${judge.nodules.total}`,
    `${joined.headline.nodules.found} of ${joined.headline.nodules.total}`,
    `${joined.headline.fp_per_scan.toFixed(1)} false alarms per scan`,
    `${joined.protagonist_scan.candidates_total} spots become ${joined.protagonist_scan.kept}`,
    `${Math.round(readJson('cache').speedups.uncached_shuffled_vs_warm)} times faster`,
    readJson('scan').voxels_total.toLocaleString('en-US'),
  ];
  expected.forEach((fragment) => assert.ok(all.includes(fragment), `missing on screen: ${fragment}`));
  const credits = await page.evaluate(() => window.__film.beats.map((beat) => beat.credits || '').join(' '));
  assert.match(credits, /LUNA16 \(CC BY 4\.0\).*LIDC-IDRI \(CC BY 3\.0\).*not a diagnostic tool/);
  await page.context().close();
});

test('every beat still draws after the window changes size', async () => {
  const errors = [];
  const page = await openDeck(SIZES[4], errors);
  const drawAll = () => page.evaluate(() => {
    const { beats, still } = window.__film;
    const gl = document.getElementById('stage').getContext('webgl2');
    return beats.map((beat, i) => { still(i, 20); return gl.getError() && `${i + 1} ${beat.title}`; }).filter(Boolean);
  });
  assert.deepEqual(await drawAll(), []);
  for (const [width, height] of [SIZES[0], SIZES[5]]) {
    await page.setViewportSize({ width, height });
    await page.waitForFunction((w) => window.innerWidth === w, width);
    // A scene without solid objects comes first: it only reads the depth that others draw into.
    await page.evaluate(() => window.__film.still(4, 20));
    assert.deepEqual(await drawAll(), [], `after resizing to ${width} x ${height}`);
  }
  assert.deepEqual(errors, []);
  await page.context().close();
});

test('the film plays, opens a proof page and returns', async () => {
  const errors = [];
  const page = await openDeck(SIZES[0], errors, '');
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.evaluate(() => window.__film.index()), 1);
  await page.keyboard.press('d');
  assert.equal(await page.evaluate(() => window.__film.proof.isOpen()), true);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.evaluate(() => window.__film.proof.isOpen()), false);
  assert.equal(await page.evaluate(() => window.__film.index()), 1);
  await page.keyboard.press('End');
  await page.waitForTimeout(1500);
  assert.deepEqual(errors, []);
  await page.context().close();
});

test('going forth and back at once keeps the words on screen', async () => {
  const page = await openDeck(SIZES[4], [], '');
  await page.waitForSelector('.film-text.on');
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowLeft');
  await page.waitForTimeout(900);
  const words = await page.evaluate(() => {
    const block = document.querySelector('.film-text');
    return { shown: block.classList.contains('on'), title: block.querySelector('.film-title').textContent, first: window.__film.beats[0].title };
  });
  assert.deepEqual(words, { shown: true, title: words.first, first: words.first });
  await page.context().close();
});

/** Runs in the page: what a visitor gets, whichever way the film was delivered. */
async function inspectDelivery() {
  await document.fonts.ready;
  const icon = Object.assign(new Image(), { src: document.querySelector('link[rel="icon"]').href });
  await icon.decode();
  return {
    words: window.__film.beats.map((beat) => `${beat.title} ${beat.caption}`),
    fonts: [...document.fonts].filter((font) => font.status === 'loaded').map((font) => font.family).sort(),
    icon: { inside: icon.src.startsWith('data:'), width: icon.naturalWidth },
  };
}

test('the website shows the same film as the single file', async () => {
  const errors = [];
  const pages = await Promise.all([HREF, SITE_HREF].map((href) => openDeck(SIZES[0], errors, '?still=1', href)));
  const [single, site] = await Promise.all(pages.map((page) => page.evaluate(inspectDelivery)));
  assert.deepEqual(site.words, single.words);
  assert.deepEqual(site.fonts, ['Archivo', 'Newsreader']);
  assert.deepEqual(single.icon, { inside: true, width: 144 });
  assert.deepEqual(site.icon, { inside: false, width: 144 }, 'Safari shows no icon that is stored inside a page');
  assert.deepEqual(errors, []);
  await Promise.all(pages.map((page) => page.context().close()));
});

test('apps that preview a link can read the website and find its picture', async () => {
  const html = fs.readFileSync(path.join(SITE, 'index.html'));
  assert.ok(html.length < LINKEDIN_PAGE_BYTES, `LinkedIn refuses a page of ${html.length} bytes`);
  assert.ok(html.indexOf('</head>') < WHATSAPP_BYTES, `the head ends only after ${html.indexOf('</head>')} bytes`);
  const page = await openDeck(SIZES[0], [], '?still=1', SITE_HREF);
  const tags = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll('meta[content]')].map((tag) => [tag.getAttribute('property') || tag.name, tag.content])));
  assert.equal(tags['og:title'], await page.title());
  assert.equal(tags['og:description'], tags.description);
  const address = tags['og:url'];
  assert.match(address, /^https:.*\/$/, 'other sites need the complete address');
  assert.ok(tags['og:image'].startsWith(address), 'the picture lies beside the page');
  const picture = fs.readFileSync(path.join(SITE, tags['og:image'].slice(address.length)));
  assert.ok(picture.length < WHATSAPP_BYTES, `the picture has ${picture.length} bytes`);
  const size = await page.evaluate(async (src) => {
    const image = Object.assign(new Image(), { src });
    await image.decode();
    return [image.naturalWidth, image.naturalHeight].map(String);
  }, `data:image/jpeg;base64,${picture.toString('base64')}`);
  assert.deepEqual(size, [tags['og:image:width'], tags['og:image:height']]);
  await page.context().close();
});

test('the built file ships no scan identifier and works without WebGL', async () => {
  assert.doesNotMatch(fs.readFileSync(HTML, 'utf8'), /1\.3\.6\.1\.4\.1\.\d+/);
  const playwright = await importPlaywright();
  const plain = await playwright.chromium.launch({ channel: 'chrome', headless: true, args: ['--disable-webgl', '--disable-3d-apis'] });
  const page = await plain.newPage();
  await page.goto(HREF);
  await page.waitForFunction(() => document.getElementById('still')?.naturalWidth > 0, null, { timeout: 20000 });
  await page.keyboard.press('ArrowRight');
  assert.match(await page.evaluate(() => document.getElementById('still').src), /webp|base64/);
  await plain.close();
});
