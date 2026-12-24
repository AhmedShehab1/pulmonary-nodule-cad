const SIZE = 96;
const SIDES = [
  { dr: -1, dc: 0, edge: [0, 0, 1, 0] },
  { dr: 1, dc: 0, edge: [0, 1, 1, 1] },
  { dr: 0, dc: -1, edge: [0, 0, 0, 1] },
  { dr: 0, dc: 1, edge: [1, 0, 1, 1] },
];

function readMask(image, offset) {
  const canvas = Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE });
  const context = canvas.getContext('2d');
  context.drawImage(image, offset, 0, SIZE, SIZE, 0, 0, SIZE, SIZE);
  const { data } = context.getImageData(0, 0, SIZE, SIZE);
  const inside = (v) => v >= 0 && v < SIZE;
  return (row, col) => inside(row) && inside(col) && data[(row * SIZE + col) * 4] >= 128;
}

/** The pixel edges between inside and outside of one 96 x 96 mask or probability tile, cut at 50%. */
export function createOutline(image, offset) {
  const isOn = readMask(image, offset);
  const cells = Array.from({ length: SIZE * SIZE }, (_, i) => [Math.floor(i / SIZE), i % SIZE]).filter(([r, c]) => isOn(r, c));
  const edges = cells.flatMap(([row, col]) =>
    SIDES.filter(({ dr, dc }) => !isOn(row + dr, col + dc)).map(({ edge }) => [col + edge[0], row + edge[1], col + edge[2], row + edge[3]]),
  );

  function draw(d, { x, y, side, color }) {
    const k = side / SIZE;
    edges.forEach(([x0, y0, x1, y1]) => d.line([[x + x0 * k, y + y0 * k], [x + x1 * k, y + y1 * k]], { color, width: 3 }));
  }
  return { draw };
}
