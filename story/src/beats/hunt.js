import { AMBER, CYAN, GREY, INK, count, mix, ramp } from '../engine/diagram.js';

const HERO_VIEW = { fade: 1, yaw: 0.3, pitch: 0.08, distance: 3.3 };

function titleBeat({ json }) {
  const { scan } = json;
  const nodule = scan.nodule;
  return {
    stage: 'The hunt',
    shortTitle: 'One nodule in 62 million voxels',
    headline: 'One nodule in 62&nbsp;million voxels',
    subtitle: `This is a real chest CT: ${count(scan.voxels_total)} measurements of one patient. Somewhere inside is a nodule ${nodule.diameter_mm.toFixed(1)} mm wide. We built a system that finds it.`,
    footnote: 'LUNA16 (CC BY 4.0), LIDC-IDRI (CC BY 3.0). Research prototype, not a diagnostic tool.',
    notes: `Everything you see on the right is the actual scan, drawn live from its voxels. The chest has ${scan.shape_irc.join(' × ')} voxels. A ball with the nodule's diameter covers ${scan.nodule_ball_voxels} of them. The same patient and the same nodule come back in every chapter. The nodule was chosen by a rule written before we saw any model output: the validation nodule closest to the median diameter.`,
    volume: { ...HERO_VIEW, bones: 0.55 },
    spin: 0.055,
    draw(d, t, { project }) {
      const p = project(nodule.center_irc);
      const show = ramp(t, 3.2, 1.2);
      d.fade(show, () => {
        const radius = mix(60, 15, show);
        d.ring(p.x, p.y, radius, { width: 2.5 });
        d.line([[p.x + radius, p.y - radius], [p.x + 70, p.y - 70], [p.x + 90, p.y - 70]], { color: AMBER, width: 1.5 });
        d.text(`${nodule.diameter_mm.toFixed(1)} mm`, p.x + 98, p.y - 63, { size: 24, color: AMBER, weight: 500 });
      });
    },
  };
}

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
    stage: 'The hunt',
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
    stage: 'The hunt',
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

export const createHuntBeats = (assets) => [titleBeat(assets), findItBeat(assets), planBeat(assets)];
