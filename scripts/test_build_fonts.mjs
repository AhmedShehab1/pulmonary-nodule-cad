/**
 * Checks that a built page carries its fonts itself. Google gives different computers different
 * addresses for the same font (a `.woff2` file on a laptop, `/l/font?kit=` on GitHub), so the real
 * build runs once with each, against a stand-in for Google.
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const BUILD = path.join(path.dirname(fileURLToPath(import.meta.url)), 'build_single_file');
const FONT = 'wOF2, then the rest of the font';
const LAPTOP = 'https://fonts.gstatic.com/s/newsreader/v26/cY9AfjOCX1hbuyalUrK4397yjIJFJpc.woff2';
const GITHUB = 'https://fonts.gstatic.com/l/font?kit=cY9qfjOCX1hbuyalUrK49dLafXjalZCs&skey=e69ba3232be0ce27&v=v26';

/** Builds the story while Google's stylesheet names `address`, and that address delivers `delivered`. */
function buildStory(address, delivered = FONT) {
  const css = `/* latin */ @font-face { font-family: 'Newsreader'; src: url(${address}) format('woff2'); }`;
  const google = `globalThis.fetch = async (url) => new Response(url.includes('googleapis') ? ${JSON.stringify(css)} : ${JSON.stringify(delivered)});`;
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'story-fonts-'));
  const out = path.join(folder, 'index.html');
  try {
    const args = ['--import', `data:text/javascript,${encodeURIComponent(google)}`, BUILD, '--act', 'story', '--out', out];
    execFileSync(process.execPath, args, { stdio: 'pipe' });
    return fs.readFileSync(out, 'utf8');
  } finally {
    fs.rmSync(folder, { recursive: true });
  }
}

for (const [where, address] of Object.entries({ 'a laptop': LAPTOP, GitHub: GITHUB })) {
  test(`a page built on ${where} carries its fonts`, () => {
    const html = buildStory(address);
    assert.ok(html.includes(`url(data:font/woff2;base64,${Buffer.from(FONT).toString('base64')})`), 'the font is not in the page');
    assert.ok(!/fonts\.(gstatic|googleapis)\.com/.test(html), 'the page still asks Google for a font');
  });
}

test('the build stops when Google delivers something else than a font', () => {
  assert.throws(() => buildStory(LAPTOP, '<html>Sorry</html>'), /Not a woff2 font/);
});

test('the build stops when a font has no address', () => {
  assert.throws(() => buildStory(''), /No font address/);
});
