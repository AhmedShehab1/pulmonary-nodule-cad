export const INK = '#eceae4';
export const GREY = '#8f969c';
export const FAINT = '#3a4046';
export const AMBER = '#ffb02e';
export const CYAN = '#4fd8ff';
export const LOGICAL = { width: 1000, height: 900 };

const FONT = 'Archivo, system-ui, sans-serif';
const TAU = Math.PI * 2;

export const clamp01 = (value) => Math.min(1, Math.max(0, value));

/** Eased 0 to 1, starting at `start` seconds and lasting `duration` seconds. */
export function ramp(t, start, duration = 0.8) {
  const p = clamp01((t - start) / duration);
  return p * p * (3 - 2 * p);
}

export const mix = (a, b, p) => a + (b - a) * p;
export const count = (value) => Math.round(value).toLocaleString('en-US').replace('-', '−');

/**
 * Drawing surface in a fixed 1000 x 900 space, so every scene is laid out once and scales to
 * any screen. Amber always means ground truth and cyan always means the model.
 */
export function createDiagram(canvas) {
  const context = canvas.getContext('2d');
  let region = { x: 0, y: 0, scale: 1 };
  let ratio = 1;

  function resize(width, height, nextRegion) {
    ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    region = nextRegion;
  }

  function begin(alpha) {
    const k = region.scale * ratio;
    context.setTransform(k, 0, 0, k, region.x * ratio, region.y * ratio);
    context.globalAlpha = alpha;
  }

  function clear() {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
  }

  /** Runs `body` with opacity multiplied by `alpha`; skips it when invisible. */
  function fade(alpha, body) {
    if (alpha <= 0.003) {
      return;
    }
    const before = context.globalAlpha;
    context.globalAlpha = before * Math.min(1, alpha);
    body();
    context.globalAlpha = before;
  }

  function text(value, x, y, { size = 22, color = INK, align = 'left', weight = 400, width = 100 } = {}) {
    context.font = `${weight} ${size}px ${FONT}`;
    context.fontStretch = width < 90 ? 'semi-condensed' : 'normal';
    context.fillStyle = color;
    context.textAlign = align;
    context.textBaseline = 'alphabetic';
    context.fillText(value, x, y);
  }

  function stroke(color, lineWidth, dash) {
    context.strokeStyle = color;
    context.lineWidth = lineWidth;
    context.setLineDash(dash || []);
    context.stroke();
    context.setLineDash([]);
  }

  function line(points, { color = GREY, width = 2, dash = null } = {}) {
    context.beginPath();
    points.forEach(([x, y], i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.lineJoin = 'round';
    stroke(color, width, dash);
  }

  function rect([x, y, w, h], { fill = null, color = null, width = 2, dash = null, radius = 0 } = {}) {
    context.beginPath();
    context.roundRect(x, y, w, h, radius);
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (color) {
      stroke(color, width, dash);
    }
  }

  function ring(x, y, radius, { color = AMBER, width = 3, dash = null, fill = null } = {}) {
    context.beginPath();
    context.arc(x, y, Math.max(radius, 0), 0, TAU);
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (width) {
      stroke(color, width, dash);
    }
  }

  const dot = (x, y, radius, color) => ring(x, y, radius, { fill: color, width: 0 });

  /** Corner brackets: the model's mark, so it differs from the ground-truth ring by shape too. */
  function bracket(x, y, half, { color = CYAN, width = 3 } = {}) {
    const arm = half * 0.45;
    [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sx, sy]) => {
      line(
        [[x + sx * (half - arm), y + sy * half], [x + sx * half, y + sy * half], [x + sx * half, y + sy * (half - arm)]],
        { color, width },
      );
    });
  }

  function arrow([x0, y0], [x1, y1], { color = GREY, width = 2 } = {}) {
    const angle = Math.atan2(y1 - y0, x1 - x0);
    const head = 11;
    line([[x0, y0], [x1, y1]], { color, width });
    line(
      [
        [x1 - head * Math.cos(angle - 0.45), y1 - head * Math.sin(angle - 0.45)],
        [x1, y1],
        [x1 - head * Math.cos(angle + 0.45), y1 - head * Math.sin(angle + 0.45)],
      ],
      { color, width },
    );
  }

  /** Draws a source rectangle `[sx, sy, sw, sh]` of an image; `smooth: false` keeps voxels visible. */
  function image(source, [sx, sy, sw, sh], [x, y, w, h = w], { smooth = true } = {}) {
    context.imageSmoothingEnabled = smooth;
    context.imageSmoothingQuality = 'high';
    context.drawImage(source, sx, sy, sw, sh, x, y, w, h);
  }

  /** Tile `index` of an atlas `{ image, columns, size }` with square tiles. */
  function tile({ image: source, columns, size }, index, target, options) {
    const rect4 = [(index % columns) * size, Math.floor(index / columns) * size, size, size];
    image(source, rect4, target, options);
  }

  function clipRect([x, y, w, h], body) {
    context.save();
    context.beginPath();
    context.rect(x, y, w, h);
    context.clip();
    body();
    context.restore();
  }

  function transformed(x, y, { angle = 0, sx = 1, sy = 1 }, body) {
    context.save();
    context.translate(x, y);
    context.rotate(angle);
    context.scale(sx, sy);
    body();
    context.restore();
  }

  /** Window pixels to diagram units. */
  const toLogical = (px, py) => [(px - region.x) / region.scale, (py - region.y) / region.scale];

  return {
    resize, begin, clear, fade, text, line, rect, ring, dot, bracket, arrow, image, tile, clipRect,
    transformed, toLogical, unit: () => region.scale,
  };
}
