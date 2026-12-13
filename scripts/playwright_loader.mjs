import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function findNpxPlaywrightPath() {
  const npxRoot = path.join(os.homedir(), '.npm', '_npx');
  if (!fs.existsSync(npxRoot)) {
    return null;
  }
  const match = fs
    .readdirSync(npxRoot)
    .map((entry) => path.join(npxRoot, entry, 'node_modules', 'playwright', 'index.mjs'))
    .find((candidate) => fs.existsSync(candidate));
  return match || null;
}

async function tryImportSpecifier(specifier) {
  try {
    const mod = await import(specifier);
    return mod.default || mod;
  } catch {
    return null;
  }
}

/**
 * Dev-only Playwright resolver: local `playwright`/`playwright-core`, then
 * `PLAYWRIGHT_MODULE_PATH`, then any cached `npx playwright` install.
 */
export async function importPlaywright() {
  const local = (await tryImportSpecifier('playwright')) || (await tryImportSpecifier('playwright-core'));
  if (local) {
    return local;
  }
  const resolved = process.env.PLAYWRIGHT_MODULE_PATH || findNpxPlaywrightPath();
  if (resolved) {
    return tryImportSpecifier(pathToFileURL(resolved).href);
  }
  throw new Error('Playwright not found. Install playwright/playwright-core or set PLAYWRIGHT_MODULE_PATH.');
}
