import { FONT_LOAD_TIMEOUT_MS } from './constants.js';

/**
 * Waits briefly for presentation webfonts before 2D canvas labels and textures
 * are drawn, timing out so blocked font requests cannot stall startup.
 *
 * @param {number} [timeoutMs=FONT_LOAD_TIMEOUT_MS]
 */
export async function waitForFonts(timeoutMs = FONT_LOAD_TIMEOUT_MS) {
  if (!document.fonts) {
    return;
  }
  let timeoutId;
  const timeoutPromise = new Promise((resolve) => {
    timeoutId = setTimeout(resolve, timeoutMs);
  });
  const fontLoadPromise = Promise.all([
    document.fonts.load('500 30px "JetBrains Mono"'),
    document.fonts.load('italic 400 20px Newsreader'),
  ])
    .then(() => document.fonts.ready)
    .catch(() => undefined);

  try {
    await Promise.race([fontLoadPromise, timeoutPromise]);
  } catch {
    // Fallback fonts remain acceptable if webfont loading fails.
  } finally {
    clearTimeout(timeoutId);
  }
}
