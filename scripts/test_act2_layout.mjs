/**
 * Act II layout checks on the offline bundle (`dist/act-2.html`) at the
 * presentation viewports: MacBook Retina (16:10) and 16:9.
 *
 * - Headlines never end with a single orphaned word.
 * - Every visible 3D text label, projected to screen pixels, stays inside the
 *   viewport, clears the HTML text block (headline, subtitle, metric, caption)
 *   and does not overlap another label.
 *
 * Label boxes are glyph boxes, not sprite boxes: `createLabel` canvases carry
 * 16 px side padding and draw 30 px text on a 96 px-tall canvas, so the
 * sprite is inset by those fractions before testing. Sprites with their own
 * canvas layout (the score readout) publish `userData.glyphInsetX`.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { importPlaywright } from './playwright_loader.mjs';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DIST_HTML = path.join(SCRIPT_DIR, '..', 'act-2-verdict', 'dist', 'act-2.html');
const BEAT_COUNT = 9;
// Sanity floor so a broken debug hook cannot pass by measuring nothing.
const MIN_LABELS_PER_VIEWPORT = 20;

const VIEWPORTS = Object.freeze([
  { name: 'MacBook Pro 14" (1512x982 @2x)', width: 1512, height: 982, deviceScaleFactor: 2 },
  { name: 'MacBook Air (1440x900 @2x)', width: 1440, height: 900, deviceScaleFactor: 2 },
  { name: 'MacBook Pro 14" windowed Chrome (1512x860 @2x)', width: 1512, height: 860, deviceScaleFactor: 2 },
  { name: '16:9 1920x1080', width: 1920, height: 1080, deviceScaleFactor: 1 },
  { name: '16:9 1280x720', width: 1280, height: 720, deviceScaleFactor: 1 },
]);

/** Pixel clearances used by `findLayoutProblems`. */
const CLEARANCE = Object.freeze({ viewportPx: 24, textBlockPx: 24, labelPx: 2 });

/**
 * Runs in the page. Groups the headline's words by rendered line and returns
 * the line count and the number of words on the last line.
 */
function measureHeadlineLines() {
  const headline = document.getElementById('h');
  const walker = document.createTreeWalker(headline, NodeFilter.SHOW_TEXT);
  const wordTops = [];
  while (walker.nextNode()) {
    const node = walker.currentNode;
    for (const match of node.data.matchAll(/\S+/g)) {
      const range = document.createRange();
      range.setStart(node, match.index);
      range.setEnd(node, match.index + match[0].length);
      wordTops.push(Math.round(range.getBoundingClientRect().top));
    }
  }
  const lineTops = [...new Set(wordTops)].sort((a, b) => a - b);
  const lastTop = lineTops[lineTops.length - 1];
  return { lines: lineTops.length, lastLineWords: wordTops.filter((top) => top === lastTop).length };
}

/**
 * Runs in the page (self-contained: Playwright serializes it). Projects every
 * visible text-label sprite to a screen-space glyph box and collects the HTML
 * text line boxes.
 */
function collectLayoutBoxes() {
  const { scene, camera } = window.__ACT2_STAGE__;
  const Vec3 = camera.position.constructor;
  scene.updateMatrixWorld(true);
  camera.updateMatrixWorld(true);
  const right = new Vec3().setFromMatrixColumn(camera.matrixWorld, 0);
  const up = new Vec3().setFromMatrixColumn(camera.matrixWorld, 1);
  const vw = window.innerWidth;
  const vh = window.innerHeight;

  const toScreen = (point) => {
    const ndc = point.clone().project(camera);
    return { x: ((ndc.x + 1) / 2) * vw, y: ((1 - ndc.y) / 2) * vh };
  };
  const defaultInset = (sprite) => {
    const side = 16 / sprite.material.map.image.width;
    return { left: side, right: side };
  };
  const glyphBox = (sprite) => {
    const center = sprite.getWorldPosition(new Vec3());
    const scale = sprite.getWorldScale(new Vec3());
    const inset = sprite.userData.glyphInsetX || defaultInset(sprite);
    const corner = (fx, fy) =>
      toScreen(
        center
          .clone()
          .addScaledVector(right, (fx - sprite.center.x) * scale.x)
          .addScaledVector(up, (fy - sprite.center.y) * scale.y),
      );
    const a = corner(inset.left, 1 - 0.33);
    const b = corner(1 - inset.right, 1 - 0.7);
    return { label: sprite.userData.label, x0: a.x, y0: a.y, x1: b.x, y1: b.y };
  };
  const isMeasurableLabel = (obj) => Boolean(obj.isSprite && obj.userData.label) && obj.material.opacity > 0.05;

  const labels = [];
  scene.traverseVisible((obj) => {
    if (isMeasurableLabel(obj)) {
      labels.push(glyphBox(obj));
    }
  });

  const textBoxes = ['h', 's', 'm', 'f'].flatMap((id) => {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById(id));
    return [...range.getClientRects()].map((rect) => ({
      label: `#${id}`,
      x0: rect.left,
      y0: rect.top,
      x1: rect.right,
      y1: rect.bottom,
    }));
  });
  return { vw, vh, labels, textBoxes };
}

/** Whether `[a0, a1]` and `[b0, b1]` come within `pad` px on one axis. */
function spansOverlap([a0, a1], [b0, b1], pad) {
  return a0 - pad < b1 && b0 - pad < a1;
}

function boxesOverlap(p, q, pad) {
  return spansOverlap([p.x0, p.x1], [q.x0, q.x1], pad) && spansOverlap([p.y0, p.y1], [q.y0, q.y1], pad);
}

function isInsideViewport(box, { vw, vh }, pad) {
  const insideX = box.x0 >= pad && box.x1 <= vw - pad;
  const insideY = box.y0 >= pad && box.y1 <= vh - pad;
  return insideX && insideY;
}

/** Lists every viewport, text-block and label-label problem for one beat. */
function findLayoutProblems(layout, clearance) {
  const { labels, textBoxes } = layout;
  return labels.flatMap((box, idx) => [
    ...(isInsideViewport(box, layout, clearance.viewportPx) ? [] : [`label "${box.label}" leaves the viewport`]),
    ...textBoxes
      .filter((text) => boxesOverlap(box, text, clearance.textBlockPx))
      .map((text) => `label "${box.label}" is within ${clearance.textBlockPx}px of ${text.label}`),
    ...labels
      .slice(idx + 1)
      .filter((other) => boxesOverlap(box, other, clearance.labelPx))
      .map((other) => `label "${box.label}" overlaps label "${other.label}"`),
  ]);
}

async function openBeat(page, href, beatNum) {
  await page.goto(`${href}?beat=${beatNum}&debug=1`, { waitUntil: 'load' });
  await page.waitForFunction(
    () => {
      const heading = document.getElementById('h')?.textContent?.trim();
      return Boolean(heading) && window.__ACT2_STAGE__ && getComputedStyle(document.getElementById('txt')).opacity === '1';
    },
    { timeout: 10000 },
  );
  // Let every reduced-motion tween and delayed beat change settle.
  await page.waitForTimeout(700);
}

async function collectViewportReport(viewport) {
  const { name, ...contextViewport } = viewport;
  const context = await browser.newContext({
    viewport: { width: contextViewport.width, height: contextViewport.height },
    deviceScaleFactor: contextViewport.deviceScaleFactor,
    reducedMotion: 'reduce',
  });
  const page = await context.newPage();
  await page.route(/^https?:/, (route) => route.abort());
  const href = pathToFileURL(DIST_HTML).href;
  const report = [];
  for (let beatNum = 1; beatNum <= BEAT_COUNT; beatNum++) {
    await openBeat(page, href, beatNum);
    const headline = await page.evaluate(measureHeadlineLines);
    const boxes = await page.evaluate(collectLayoutBoxes);
    const layout = { labelCount: boxes.labels.length, problems: findLayoutProblems(boxes, CLEARANCE) };
    report.push({ beatNum, headline, layout });
  }
  await context.close();
  return { name, report };
}

let browser;
const reports = [];

test.before(async () => {
  assert.ok(fs.existsSync(DIST_HTML), `Missing ${DIST_HTML}; run npm run build:act-2 first.`);
  const playwright = await importPlaywright();
  browser = await playwright.chromium.launch({ channel: 'chrome', headless: true });
  for (const viewport of VIEWPORTS) {
    reports.push(await collectViewportReport(viewport));
  }
});

test.after(async () => {
  await browser?.close();
});

test('No orphaned headline words on any beat at MacBook and 16:9 viewports', () => {
  const failures = reports.flatMap(({ name, report }) =>
    report
      .filter(({ headline }) => headline.lines > 1 && headline.lastLineWords < 2)
      .map(({ beatNum }) => `beat ${beatNum} @ ${name}`),
  );
  assert.deepEqual(failures, [], `Orphaned headline words:\n${failures.join('\n')}`);
});

test('3D labels stay on screen, clear the text block, and do not overlap', () => {
  reports.forEach(({ name, report }) => {
    const measured = report.reduce((sum, { layout }) => sum + layout.labelCount, 0);
    assert.ok(measured >= MIN_LABELS_PER_VIEWPORT, `${name}: only ${measured} labels measured`);
  });
  const failures = reports.flatMap(({ name, report }) =>
    report.flatMap(({ beatNum, layout }) => layout.problems.map((problem) => `beat ${beatNum} @ ${name}: ${problem}`)),
  );
  assert.deepEqual(failures, [], `Layout problems:\n${failures.join('\n')}`);
});
