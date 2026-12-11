/**
 * Parses a 1-based `?beat=N` URL query parameter into a clamped 0-based beat index.
 *
 * @param {string} search - Typically `window.location.search`
 * @param {number} beatCount
 * @returns {number}
 */
export function parseInitialBeatIndex(search, beatCount) {
  if (!beatCount || beatCount < 1) {
    return 0;
  }
  const raw = new URLSearchParams(search).get('beat');
  if (!raw || !/^\d+$/.test(raw.trim())) {
    return 0;
  }
  const oneBased = Number.parseInt(raw.trim(), 10);
  if (oneBased < 1) {
    return 0;
  }
  return Math.min(beatCount - 1, oneBased - 1);
}
