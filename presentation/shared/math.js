/**
 * Linearly interpolates between two numeric values.
 * @param {number} from
 * @param {number} to
 * @param {number} factor
 * @returns {number}
 */
export function lerp(from, to, factor) {
  return from + (to - from) * factor;
}

/**
 * Symmetric cubic ease-in-out curve on [0, 1].
 * @param {number} progress
 * @returns {number}
 */
export function easeInOutCubic(progress) {
  return progress < 0.5
    ? 4 * progress ** 3
    : 1 - (-2 * progress + 2) ** 3 / 2;
}
