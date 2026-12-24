import { AMBER, CYAN, GREY, INK, ramp } from './diagram.js';

/**
 * Every nodule of a split as its real CT tile. Found nodules are bright with a solid amber
 * ring; missed ones stay dark with a dashed grey ring, so the state never depends on colour.
 */
export function drawWall(d, { image, meta, flags, box, columns, t, start = 0.4 }) {
  const step = box.w / columns;
  const side = step - 6;
  let lit = 0;
  meta.nodules.forEach((_, i) => {
    const x = box.x + (i % columns) * step;
    const y = box.y + Math.floor(i / columns) * step;
    const on = flags[i] ? ramp(t, start + lit * 0.028, 0.4) : 0;
    lit += flags[i] ? 1 : 0;
    d.fade(0.3 + 0.7 * on, () => d.tile({ image, columns: meta.columns, size: meta.tile }, i, [x, y, side]));
    d.fade(1 - on, () => d.ring(x + side / 2, y + side / 2, side * 0.3, { color: '#6d747a', width: 1.5, dash: [4, 4] }));
    d.fade(on, () => d.ring(x + side / 2, y + side / 2, side * 0.3, { color: AMBER, width: 2.5 }));
  });
}

/** Axes with a hairline grid. Returns functions from data to diagram units. */
export function drawAxes(d, { box, x, y, xTitle, yTitle }) {
  const toX = (v) => box.x + (x.scale(v) - x.scale(x.domain[0])) / (x.scale(x.domain[1]) - x.scale(x.domain[0])) * box.w;
  const toY = (v) => box.y + box.h - ((v - y.domain[0]) / (y.domain[1] - y.domain[0])) * box.h;
  y.ticks.forEach((v) => {
    d.line([[box.x, toY(v)], [box.x + box.w, toY(v)]], { color: '#23282c', width: 1 });
    d.text(y.format(v), box.x - 12, toY(v) + 7, { size: 20, color: GREY, align: 'right' });
  });
  x.ticks.forEach((v) => d.text(x.format(v), toX(v), box.y + box.h + 32, { size: 20, color: GREY, align: 'center' }));
  d.text(xTitle, box.x + box.w / 2, box.y + box.h + 68, { size: 21, color: GREY, align: 'center' });
  d.text(yTitle, box.x, box.y - 22, { size: 21, color: GREY });
  return { toX, toY };
}

/** A line that draws itself from left to right as `progress` goes from 0 to 1. */
export function drawSeries(d, points, progress, { color, dash = null, width = 3.5, dots = true }) {
  const reach = progress * (points.length - 1);
  const shown = points.slice(0, Math.floor(reach) + 1);
  const next = points[shown.length];
  if (next) {
    const [a, f] = [shown[shown.length - 1], reach - Math.floor(reach)];
    shown.push([a[0] + (next[0] - a[0]) * f, a[1] + (next[1] - a[1]) * f]);
  }
  d.line(shown, { color, width, dash });
  if (dots) {
    points.slice(0, Math.floor(reach) + 1).forEach(([x, y]) => d.dot(x, y, 5, color));
  }
}

/** Vertical score bar with the decision line; the score climbs to its value. */
export function drawScore(d, { x, y, h, score, threshold, t, start = 1 }) {
  const grown = score * ramp(t, start, 1.6);
  const passed = grown > threshold;
  const toY = (v) => y + h - v * h;
  d.rect([x, y, 64, h], { fill: '#171a1d' });
  d.rect([x, toY(grown), 64, grown * h], { fill: passed ? AMBER : CYAN });
  d.line([[x - 14, toY(threshold)], [x + 78, toY(threshold)]], { color: INK, width: 3 });
  d.text(`needed ${threshold.toFixed(3)}`, x + 90, toY(threshold) + 7, { size: 22 });
  return { top: toY(grown), passed };
}

export const percent = (v) => `${Math.round(v * 100)}%`;

/** One decimal, for values that would otherwise round up to 100%. */
export const percent1 = (v) => `${(v * 100).toFixed(1)}%`;
