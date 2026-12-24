export const clamp01 = (x) => Math.min(1, Math.max(0, x));

/** Starts and ends gently, with a long settle: the feel of a heavy camera. */
export function glide(x) {
  const p = clamp01(x);
  return p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2;
}

/** 0 to 1 between `start` and `start + length` seconds. */
export const ramp = (t, start, length = 1) => glide((t - start) / length);

/** Slow motion that never stops abruptly and never runs away during a long pause. */
export const drift = (t, rate, reach = 45) => rate * reach * (1 - Math.exp(-t / reach));

const LOGARITHMIC = new Set(['dist', 'focus']);

function mixValue(key, from, to, p) {
  const bySize = LOGARITHMIC.has(key) && Math.min(from, to) > 0;
  if (bySize) {
    return Math.exp(Math.log(from) + (Math.log(to) - Math.log(from)) * p);
  }
  return from + (to - from) * p;
}

/**
 * Blends two sets of numbers. Every value moves over `length` seconds unless `timing` gives it
 * its own `[start, length]`, so one move can hand over to the next.
 */
export function blend(from, to, t, { length, timing = {} }) {
  const out = {};
  Object.keys(to).forEach((key) => {
    const [start, own] = timing[key] || [0, length];
    const p = own <= 0 ? Number(t >= start) : glide((t - start) / own);
    out[key] = mixValue(key, from[key] ?? to[key], to[key], p);
  });
  return out;
}
