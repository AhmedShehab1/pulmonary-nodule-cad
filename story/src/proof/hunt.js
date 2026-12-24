import { AMBER, CYAN, GREY, INK, count, mix, ramp } from './diagram.js';

const SCROLL_SECONDS = 9;

/** Which slice is on screen: an automatic pass that ends on the nodule, plus the viewer's own scrolling. */
function currentTile(indices, target, t, scroll) {
  const home = indices.reduce((best, value, i) => (Math.abs(value - target) < Math.abs(indices[best] - target) ? i : best), 0);
  const auto = Math.round(mix(indices.length - 1, home, ramp(t, 0.4, SCROLL_SECONDS)));
  return Math.min(indices.length - 1, Math.max(0, auto + scroll));
}

function findItBeat({ json, images }) {
  const { scan } = json;
  const { indices, columns, size } = scan.slices;
  const [, row, col] = scan.nodule.center_irc;
  const side = 840;
  const at = { x: 80, y: 20 };
  const k = side / scan.shape_irc[1];
  return {
    id: 'find',
    shortTitle: 'Can you find it?',
    headline: 'Can you find it?',
    subtitle: `A radiologist reads the scan one slice at a time. This one has ${scan.shape_irc[0]} slices, and the nodule appears on about ${scan.nodule_ball_slices} of them.`,
    metric: 'Use the up and down arrow keys to scroll through the scan yourself.',
    notes: 'Give the audience a few seconds before the ring appears. Then scroll up and down: the vessels run through many slices, the nodule appears and disappears within a few. That is why a single slice is not enough, and why every model in this project looks at neighbouring slices too.',
    draw(d, t, { scroll }) {
      const index = currentTile(indices, scan.nodule.center_irc[0], t, scroll);
      d.tile({ image: images.slices, columns, size }, index, [at.x, at.y, side]);
      d.rect([944, at.y, 4, side], { fill: '#23282c' });
      d.rect([938, at.y + side * (1 - indices[index] / scan.shape_irc[0]) - 2, 16, 4], { fill: INK });
      d.text(`Slice ${indices[index]} of ${scan.shape_irc[0]}`, at.x + 14, at.y + side + 32, { size: 22, color: GREY });

      const near = Math.abs(indices[index] - scan.nodule.center_irc[0]) <= 2;
      d.fade(near ? ramp(t, SCROLL_SECONDS + 2.5, 0.8) : 0, () => {
        const [x, y] = [at.x + col * k, at.y + row * k];
        d.ring(x, y, 24, { width: 3 });
        d.text('Here', x + 34, y + 8, { size: 26, color: AMBER, weight: 500 });
      });
    },
  };
}

const PLAN = [
  { title: 'The scout', name: '2D U-Net', question: 'Where should we look?', y: 400 },
  { title: 'The judge', name: '3D CNN', question: 'Is it a nodule?', y: 640 },
];

function planBeat({ json, images }) {
  const { scan } = json;
  const slice = scan.slices.indices.findIndex((i) => i >= scan.nodule.center_irc[0]);
  return {
    id: 'plan',
    shortTitle: 'A scout and a judge',
    headline: 'A scout and a&nbsp;judge',
    subtitle: 'The system has two networks. The <b>scout</b> sweeps the whole scan and marks suspicious spots. The <b>judge</b> looks closely at each spot and decides. We built the judge first, because a public list of spots let us train it on its own.',
    notes: 'This is the map for the whole talk. The scout is a 2D U-Net (segmentation). The judge is a small 3D convolutional network (classification). The order of the story is the order in which we built it: first the data, then the judge, then the scout, then both together on patients they had never seen.',
    draw(d, t) {
      const { columns, size } = scan.slices;
      d.fade(ramp(t, 0.2), () => {
        for (let k = 3; k >= 0; k--) {
          d.tile({ image: images.slices, columns, size }, slice + k * 9, [60 + k * 16, 60 + (3 - k) * 14, 210]);
          d.rect([60 + k * 16, 60 + (3 - k) * 14, 210, 210], { color: '#4a5157', width: 1 });
        }
        d.text('One CT scan', 340, 170, { size: 30, weight: 500 });
        d.text(`${count(scan.voxels_total)} voxels`, 340, 206, { size: 22, color: GREY });
      });
      PLAN.forEach((step, i) => {
        d.fade(ramp(t, 1 + i * 1.3), () => {
          d.arrow([165, step.y - 92], [165, step.y - 14], { color: GREY });
          d.rect([60, step.y, 210, 140], { color: CYAN, width: 2, radius: 6 });
          d.text(step.title, 165, step.y + 66, { size: 30, align: 'center', weight: 500 });
          d.text(step.name, 165, step.y + 100, { size: 21, align: 'center', color: GREY });
          d.text(step.question, 340, step.y + 66, { size: 30, weight: 500 });
        });
      });
      d.fade(ramp(t, 1.5), () => d.text('Marks many spots. Must not miss a nodule.', 340, 502, { size: 22, color: GREY }));
      d.fade(ramp(t, 2.8), () => d.text('Rejects almost all of them. Must keep the nodule.', 340, 742, { size: 22, color: GREY }));
      d.fade(ramp(t, 3.6), () => {
        d.arrow([165, 788], [165, 836], { color: AMBER });
        d.ring(165, 864, 17, { width: 3.5 });
        d.text('A short list of nodules', 340, 872, { size: 30, weight: 500 });
      });
    },
  };
}

export const huntProofs = (assets) => [findItBeat(assets), planBeat(assets)];
