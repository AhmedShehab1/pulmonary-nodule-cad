import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { countClassifierParams } from '../act-2-verdict/src/data/metrics.js';
import { importPlaywright } from './playwright_loader.mjs';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const ACT2_ASSETS_DIR = path.join(REPO_ROOT, 'presentation', 'assets', 'act-2');
const DIST_HTML = path.join(REPO_ROOT, 'act-2-verdict', 'dist', 'act-2.html');

const MIME_BY_EXT = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
};

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function loadRunRecord(entry) {
  const runDir = path.join(ACT2_ASSETS_DIR, 'runs', entry.run_name);
  const curvePath = path.join(ACT2_ASSETS_DIR, 'curves', `${entry.run_name}.json`);
  const evalTestPath = path.join(runDir, 'eval_test.json');
  return {
    runName: entry.run_name,
    runSummary: readJson(path.join(runDir, 'run_summary.json')),
    evalVal: readJson(path.join(runDir, 'eval_val.json')),
    evalTest: fs.existsSync(evalTestPath) ? readJson(evalTestPath) : null,
    curves: fs.existsSync(curvePath) ? readJson(curvePath) : null,
  };
}

function loadSourceGroundTruth() {
  const runsIndex = readJson(path.join(ACT2_ASSETS_DIR, 'runs', 'index.json'));
  const cropsMeta = readJson(path.join(ACT2_ASSETS_DIR, 'crops', 'act2_crops.json'));
  const cropsManifest = readJson(path.join(ACT2_ASSETS_DIR, 'crops', 'manifest.json'));
  const byComment = Object.fromEntries(runsIndex.runs.map((entry) => [entry.comment, loadRunRecord(entry)]));

  const winner = byComment.balanced_aug_nonoise_e30_s1;
  const layout = cropsMeta.atlas_layout;
  const inputShape = [layout.center_depth_index * 2, layout.tile_height, layout.tile_width];
  const params = countClassifierParams(winner.runSummary.config.conv_channels, inputShape);
  return { runsIndex, cropsMeta, cropsManifest, byComment, winner, inputShape, params };
}

function resolveStaticPath(rootDir, reqUrl) {
  const urlPath = decodeURIComponent((reqUrl || '/').split('?')[0]);
  const candidate = path.join(rootDir, urlPath);
  if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
    return path.join(candidate, 'index.html');
  }
  return candidate;
}

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const filePath = resolveStaticPath(rootDir, req.url);
      if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME_BY_EXT[ext] || 'application/octet-stream' });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

async function readBeatDom(page, url) {
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(
    () => {
      const heading = document.getElementById('h')?.textContent?.trim();
      const txt = document.getElementById('txt');
      return Boolean(heading) && txt && getComputedStyle(txt).opacity === '1';
    },
    { timeout: 10000 },
  );
  return page.evaluate(() => {
    const metricEl = document.getElementById('m');
    return {
      h: document.getElementById('h').textContent,
      s: document.getElementById('s').textContent,
      m: metricEl.textContent,
      f: document.getElementById('f').textContent,
      nt: document.getElementById('nt').textContent,
      dataMissing: metricEl.classList.contains('data-missing'),
    };
  });
}

function assertBeat01And02(beats, gt) {
  const { byComment, winner, params } = gt;
  const unbal = byComment.unbalanced_baseline_s1;
  assert.equal(beats[1].m, `NoduleClassifier3D · ${params.total.toLocaleString('en-US')} trainable parameters`);
  assert.ok(beats[1].nt.includes(`trainable_params=${params.total}`));
  assert.ok(beats[1].nt.includes(`conv_channels = ${winner.runSummary.config.conv_channels}`));

  const trapAt05 = unbal.evalVal.at_threshold_0_5;
  assert.equal(beats[2].h, `${trapAt05.accuracy_trap_context.accuracy_pct.toFixed(2)}% accurate. Zero nodules.`);
  assert.ok(beats[2].s.includes(unbal.evalVal.data.candidates.toLocaleString('en-US')));
  assert.equal(beats[2].m, `${trapAt05.nodules.found} / ${trapAt05.nodules.total} nodules`);
}

function assertBeat03to05(beats, gt) {
  const { byComment, winner } = gt;
  const bal = byComment.balanced_only_s1;
  const nn1 = byComment.balanced_aug_nonoise_s1;
  const nn2 = byComment.balanced_aug_nonoise_s2;
  const n1 = byComment.balanced_aug_s1;
  const n2 = byComment.balanced_aug_s2;

  const balAt = bal.evalVal.at_chosen_threshold;
  const balAt05 = bal.evalVal.at_threshold_0_5;
  const balEpochs = bal.curves.epochs;
  const lastTrainPct = (balEpochs[balEpochs.length - 1].train.recall * 100).toFixed(1);
  const bestValPct = (balEpochs.find((ep) => ep.epoch === bal.runSummary.best.epoch).val.recall * 100).toFixed(1);
  assert.equal(
    beats[3].m,
    `${balAt.nodules.found} / ${balAt.nodules.total} nodules @ ≤${bal.evalVal.threshold_rule.max_fp_per_scan} false alarms/scan`,
  );
  assert.ok(beats[3].s.includes(`${bal.runSummary.data.train.positive_count} training positives`));
  assert.ok(beats[3].s.includes(`${lastTrainPct}% (per candidate @ ${balAt05.threshold})`));
  assert.ok(beats[3].nt.includes(`${bestValPct}%`));

  const cfg = nn1.runSummary.config;
  const nn1Found = nn1.evalVal.at_chosen_threshold.nodules.found;
  const totalVal = nn1.evalVal.at_chosen_threshold.nodules.total;
  assert.ok(beats[4].s.includes(`${(1 - cfg.augment_scale).toFixed(1)}–${(1 + cfg.augment_scale).toFixed(1)}× per-axis scale`));
  assert.ok(beats[4].s.includes(`±${Math.round(cfg.augment_offset * 100)}% half-width shift`));
  assert.equal(beats[4].m, `${nn1Found} / ${totalVal} nodules (both seeds)`);
  assert.ok(beats[4].nt.includes(`${winner.evalVal.at_chosen_threshold.nodules.found} / ${totalVal}`));

  const nn2Found = nn2.evalVal.at_chosen_threshold.nodules.found;
  const n1Found = n1.evalVal.at_chosen_threshold.nodules.found;
  const n2Found = n2.evalVal.at_chosen_threshold.nodules.found;
  assert.equal(beats[5].s, 'On subset0 noise looked better; on subsets 0–5 both seeds favor no noise. Small but consistent.');
  assert.equal(beats[5].m, `subsets 0–5: ${n1Found}, ${n2Found} / ${totalVal} noise · ${nn1Found}, ${nn2Found} / ${totalVal} no noise`);
  assert.ok(beats[5].nt.includes('14/17'));
  assert.ok(beats[5].nt.includes('pilot, not recorded'));
}

function assertBeat06to09(beats, gt) {
  const { winner, cropsMeta } = gt;
  const valAt = winner.evalVal.at_chosen_threshold;
  const testAt = winner.evalTest.at_chosen_threshold;
  const protagCrop = cropsMeta.protagonist;
  const failCrop = cropsMeta.failure_case;

  assert.equal(beats[6].h, `Roughly ${Math.round(testAt.fp_per_scan)} false alarms per scan.`);
  assert.equal(
    beats[6].m,
    `Val: ${valAt.nodules.found}/${valAt.nodules.total} @ ${valAt.fp_per_scan.toFixed(2)} FP/scan · Test: ${testAt.nodules.found}/${testAt.nodules.total} @ ${testAt.fp_per_scan.toFixed(2)} FP/scan`,
  );
  assert.equal(
    beats[6].f,
    `Candidate-list ceiling: held-out test ${testAt.nodules.v2_ceiling} of ${testAt.nodules.total} · validation ${valAt.nodules.v2_ceiling} of ${valAt.nodules.total}`,
  );
  winner.evalVal.froc.forEach((pt) => assert.ok(beats[6].nt.includes(`${pt.target_fp_per_scan}→${pt.nodules_found}`)));
  winner.evalTest.froc.forEach((pt) => assert.ok(beats[6].nt.includes(`${pt.target_fp_per_scan}→${pt.nodules_found}`)));

  const ceilPct = (testAt.nodules.recall_within_ceiling * 100).toFixed(1);
  assert.equal(beats[7].h, `${testAt.nodules.found} of ${testAt.nodules.total} nodules.`);
  assert.equal(beats[7].s, `subset9: ${winner.evalTest.data.scans} scans the model never saw.`);
  assert.equal(
    beats[7].m,
    `The Act I nodule (${protagCrop.diameter_mm.toFixed(1)} mm) · score ${protagCrop.score.toFixed(3)} > ${cropsMeta.threshold.toFixed(3)} · FOUND`,
  );
  assert.equal(
    beats[7].f,
    `Candidate list reaches ${testAt.nodules.v2_ceiling} of ${testAt.nodules.total} (${ceilPct}% within ceiling) · This scan also has ${winner.evalTest.protagonist.false_positives_at_threshold} false alarms at threshold`,
  );

  assert.ok(beats[8].s.includes(`scan #${failCrop.scan_ordinal}`));
  assert.ok(beats[8].s.includes(failCrop.score.toFixed(3)));
  assert.equal(beats[8].m, `${failCrop.diameter_mm.toFixed(1)} mm · score ${failCrop.score.toFixed(2)}`);

  assert.ok(beats[9].s.includes(`${testAt.nodules.found} of ${testAt.nodules.total} nodules at ${testAt.fp_per_scan.toFixed(2)} FP/scan`));
  assert.ok(beats[9].f.includes('Research prototype, not a diagnostic tool.'));
}

/**
 * Groups the headline's words by rendered line (word `Range` top edge) and
 * returns the line count and the number of words on the last line.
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

function attachConsoleErrorCollector(page) {
  const errors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      errors.push(msg.text());
    }
  });
  return errors;
}

function assertAllAssetsExistAndClean(assetList, gt) {
  assert.equal(assetList.length, 20);
  for (const relPath of assetList) {
    assert.ok(fs.existsSync(path.join(REPO_ROOT, relPath)), `Asset missing on disk: ${relPath}`);
    assert.ok(!relPath.endsWith('manifest.json'), `Forbidden manifest accessed: ${relPath}`);
  }
  const html = fs.readFileSync(DIST_HTML, 'utf8');
  assert.ok(!/1\.3\.6\.1\.4\.1\.\d+/.test(html), 'DICOM UID leaked into dist/act-2.html');
  assert.ok(!html.includes(gt.cropsManifest.protagonist.series_uid));
  assert.ok(!html.includes(gt.cropsManifest.failure_case.series_uid));
}

function mutateEmbeddedAssetsInit({ unbalName, balName }) {
  let realPayload = null;
  Object.defineProperty(window, '__EMBEDDED_ACT2_ASSETS__', {
    configurable: true,
    get: () => realPayload,
    set: (value) => {
      const clone = structuredClone(value);
      delete clone.runs[unbalName].eval_val;
      delete clone.curves[balName];
      realPayload = clone;
    },
  });
}

let browser;
let staticServer;
let httpBaseUrl;
let groundTruth;

test.before(async () => {
  assert.ok(fs.existsSync(DIST_HTML), `Missing ${DIST_HTML}; run npm run build:act-2 first.`);
  groundTruth = loadSourceGroundTruth();
  const playwright = await importPlaywright();
  browser = await playwright.chromium.launch({ channel: 'chrome', headless: true });
  const srv = await startStaticServer(REPO_ROOT);
  staticServer = srv.server;
  httpBaseUrl = `http://127.0.0.1:${srv.port}`;
});

test.after(async () => {
  await browser?.close();
  staticServer?.close();
});

test('1. Playwright asset audit: dev server & dist/act-2.html read only existing assets and zero UIDs', async () => {
  const httpContext = await browser.newContext({ reducedMotion: 'reduce' });
  const httpPage = await httpContext.newPage();
  const networkAssets = [];
  httpPage.on('response', (res) => {
    const pathname = new URL(res.url()).pathname;
    if (pathname.startsWith('/presentation/assets/act-2/')) {
      networkAssets.push({ path: pathname.slice(1), status: res.status() });
    }
  });
  await readBeatDom(httpPage, `${httpBaseUrl}/act-2-verdict/?beat=1`);
  const httpLog = await httpPage.evaluate(() => window.__ACT2_ASSET_LOG__);
  await httpContext.close();

  const fileContext = await browser.newContext({ reducedMotion: 'reduce' });
  const filePage = await fileContext.newPage();
  await filePage.route(/^https?:/, (route) => route.abort());
  await readBeatDom(filePage, `${pathToFileURL(DIST_HTML).href}?beat=1`);
  const embeddedLog = await filePage.evaluate(() => window.__ACT2_ASSET_LOG__);
  await fileContext.close();

  assert.equal(httpLog.mode, 'http');
  assert.equal(embeddedLog.mode, 'embedded');
  assert.equal(httpLog.failed.length, 0);
  assert.equal(embeddedLog.failed.length, 0);
  assert.ok(networkAssets.every((entry) => entry.status === 200));

  const sortedNetwork = networkAssets.map((e) => e.path).sort();
  const sortedHttpLog = [...httpLog.loaded].sort();
  const sortedEmbedded = [...embeddedLog.loaded].sort();
  assert.deepEqual(sortedNetwork, sortedHttpLog);
  assert.deepEqual(sortedEmbedded, sortedHttpLog);
  assertAllAssetsExistAndClean(sortedEmbedded, groundTruth);

  console.log('\n[HTTP DEV SERVER FETCHED ASSETS]', JSON.stringify(sortedNetwork, null, 2));
  console.log('[DIST/ACT-2.HTML EMBEDDED READ ASSETS]', JSON.stringify(sortedEmbedded, null, 2));
});

test('2. Automated provenance: every on-screen metric across Beats 01-09 in dist/act-2.html matches source JSON', async () => {
  const context = await browser.newContext({ reducedMotion: 'reduce' });
  const page = await context.newPage();
  await page.route(/^https?:/, (route) => route.abort());

  const beats = {};
  const fileHref = pathToFileURL(DIST_HTML).href;
  for (let beatNum = 1; beatNum <= 9; beatNum++) {
    beats[beatNum] = await readBeatDom(page, `${fileHref}?beat=${beatNum}`);
    assert.equal(beats[beatNum].dataMissing, false, `Unexpected dataMissing on beat ${beatNum}`);
  }
  await context.close();

  assertBeat01And02(beats, groundTruth);
  assertBeat03to05(beats, groundTruth);
  assertBeat06to09(beats, groundTruth);
});

test('3. Missing embedded assets show visible "data missing" state and log console.error', async () => {
  const unbalName = groundTruth.byComment.unbalanced_baseline_s1.runName;
  const balName = groundTruth.byComment.balanced_only_s1.runName;
  const context = await browser.newContext({ reducedMotion: 'reduce' });
  const page = await context.newPage();
  const errors = attachConsoleErrorCollector(page);
  await page.addInitScript(mutateEmbeddedAssetsInit, { unbalName, balName });

  const fileHref = pathToFileURL(DIST_HTML).href;
  const beat2 = await readBeatDom(page, `${fileHref}?beat=2`);
  assert.equal(beat2.dataMissing, true);
  assert.equal(beat2.m, 'data missing');
  assert.ok(!beat2.h.includes('99.76'));
  assert.ok(!beat2.m.includes('0 / 77'));

  const beat3 = await readBeatDom(page, `${fileHref}?beat=3`);
  assert.equal(beat3.dataMissing, true);
  assert.ok(beat3.m.includes('curves: data missing'));

  const beat7 = await readBeatDom(page, `${fileHref}?beat=7`);
  assert.equal(beat7.dataMissing, false);
  assert.equal(beat7.h, `${groundTruth.winner.evalTest.at_chosen_threshold.nodules.found} of ${groundTruth.winner.evalTest.at_chosen_threshold.nodules.total} nodules.`);

  assert.ok(errors.some((line) => line.includes(`${unbalName}/eval_val.json`)));
  assert.ok(errors.some((line) => line.includes(`curves/${balName}.json`)));
  await context.close();
});

test('4. Aborted HTTP assets show visible "data missing" state and log console.error', async () => {
  const context = await browser.newContext({ reducedMotion: 'reduce' });
  const page = await context.newPage();
  const errors = attachConsoleErrorCollector(page);
  await page.route('**/eval_test.json', (route) => route.abort());
  await page.route('**/beat08_failure_crop_atlas.png', (route) => route.abort());

  const beat7 = await readBeatDom(page, `${httpBaseUrl}/act-2-verdict/?beat=7`);
  assert.equal(beat7.dataMissing, true);
  assert.equal(beat7.m, 'data missing');
  assert.ok(!beat7.h.includes('96'));

  const beat8 = await readBeatDom(page, `${httpBaseUrl}/act-2-verdict/?beat=8`);
  assert.equal(beat8.dataMissing, true);
  assert.equal(beat8.m, 'data missing');
  assert.ok(!beat8.m.includes('0.33'));

  assert.ok(errors.some((line) => line.includes('eval_test.json')));
  assert.ok(errors.some((line) => line.includes('beat08_failure_crop_atlas.png')));
  await context.close();
});

test('5. No orphaned headline words on any beat at 1920x1080 and 1280x720', async () => {
  const fileHref = pathToFileURL(DIST_HTML).href;
  for (const viewport of [{ width: 1920, height: 1080 }, { width: 1280, height: 720 }]) {
    const context = await browser.newContext({ viewport, reducedMotion: 'reduce' });
    const page = await context.newPage();
    await page.route(/^https?:/, (route) => route.abort());
    for (let beatNum = 1; beatNum <= 9; beatNum++) {
      const dom = await readBeatDom(page, `${fileHref}?beat=${beatNum}`);
      const { lines, lastLineWords } = await page.evaluate(measureHeadlineLines);
      const label = `beat ${beatNum} @ ${viewport.width}x${viewport.height}: "${dom.h}"`;
      assert.ok(lines === 1 || lastLineWords >= 2, `Orphaned headline word on ${label}`);
    }
    await context.close();
  }
});
