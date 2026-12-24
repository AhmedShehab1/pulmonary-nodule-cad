import { AMBER, CYAN, GREY, INK, count, mix, ramp } from '../engine/diagram.js';
import { drawAxes, drawSeries, drawWall, percent } from '../engine/charts.js';
import { createOutline } from '../engine/outline.js';

const SCOUT = 'The scout';
const EXAM = 'The exam';
const SCAN_VIEW = { fade: 1, yaw: -0.2, pitch: 0.12, distance: 3.2, vessels: 0.45 };

function listBeat({ json }) {
  const { scan, candidates } = json;
  const spots = candidates.candidates.map(([x, y, z]) => {
    const [ox, oy, oz] = scan.origin_xyz_mm;
    const [sx, sy, sz] = scan.spacing_xyz_mm;
    return [(z - oz) / sz, (y - oy) / sy, (x - ox) / sx];
  });
  return {
    stage: SCOUT,
    shortTitle: 'A new patient has no list',
    headline: 'A new patient has no&nbsp;list',
    subtitle: 'The judge only grades spots that somebody hands it. In LUNA16 that list comes in a file. A new patient walks in with a scan and <b>no file</b>. Without a list, the judge has nothing to look at.',
    metric: 'So we need a scout: a network that reads the whole scan and writes the list itself.',
    notes: 'This is the bridge between the two halves of the project. Watch the dots vanish: that is what happens to our classifier outside the benchmark. Segmentation is what turns a benchmark exercise into a system that takes a scan and returns nodules.',
    volume: SCAN_VIEW,
    spin: 0.05,
    draw(d, t, { project }) {
      spots.forEach((irc, i) => {
        const gone = ramp(t, 2 + (i % 89) * 0.02, 0.5);
        d.fade(1 - gone, () => {
          const p = project(irc);
          d.dot(p.x, p.y, 3, '#b9c4ca');
        });
      });
    },
  };
}

function ballBeat({ json, images }) {
  const { scan } = json;
  const { nodule } = scan;
  const [sx, , sz] = scan.spacing_xyz_mm;
  const side = 270;
  const zoom = side / 48;
  // The mask uses the annotated centre, which lies a little off the middle of the box.
  const offset = nodule.annotation_xyz_mm.map((v, i) => (v - scan.origin_xyz_mm[i]) / scan.spacing_xyz_mm[i]);
  const [index, row, col] = nodule.center_irc;
  const cx = (24.5 + offset[0] - col) * zoom;
  const cy = (24.5 + offset[1] - row) * zoom;
  const steps = [-2, -1, 0, 1, 2, 3];
  const radius = nodule.diameter_mm / 2;
  return {
    stage: SCOUT,
    shortTitle: 'No outlines, so we made balls',
    headline: 'No outlines, so we made&nbsp;balls',
    subtitle: 'To train a scout we need the right answer for every pixel. LUNA16 gives only a centre and a diameter. So we paint a <b>ball of that size</b> and tell the network: these pixels are nodule.',
    metric: 'A real nodule is not a perfect ball. Our scores say how well the scout matches the ball, not a doctor\'s outline.',
    notes: `For our nodule the ball covers ${scan.nodule_ball_voxels} voxels on ${scan.nodule_ball_slices} slices. Distances are measured in millimetres, so the ball stays round even though voxels are taller than they are wide. This is the honest weak point of the segmentation: the shape target is approximate. It is good enough to learn where to look, which is the scout's only job. Code: masks.py.`,
    draw(d, t) {
      steps.forEach((step, i) => {
        const [x, y] = [40 + (i % 3) * 306, 120 + Math.floor(i / 3) * 340];
        const height = Math.abs(index + step - offset[2]) * sz;
        const r = Math.sqrt(Math.max(0, radius ** 2 - height ** 2)) / sx;
        d.fade(ramp(t, 0.2 + i * 0.12), () => {
          d.tile({ image: images.crop, columns: 8, size: 48 }, 16 + step, [x, y, side]);
          d.text(`slice ${index + step}`, x, y + side + 28, { size: 20, color: GREY });
        });
        d.fade(r > 0 ? ramp(t, 1.4 + i * 0.25) : 0, () => {
          d.ring(x + cx, y + cy, r * zoom, { width: 2, fill: 'rgba(255,176,46,0.42)' });
        });
      });
      d.fade(ramp(t, 0.8), () => {
        d.text(`Annotated diameter ${nodule.diameter_mm.toFixed(1)} mm`, 40, 56, { size: 26, weight: 500 });
        d.text('The ball is widest at the centre slice and shrinks above and below it.', 40, 88, { size: 21, color: GREY });
      });
    },
  };
}

function unetLayout(shapes) {
  const down = shapes.slice(0, 5).map((shape, i) => ({ shape, x: 30 + i * 62, y: 150 + i * 134, w: 150 - i * 21 }));
  const up = shapes.slice(5).map((shape, i) => ({ shape, x: 812 - (3 - i) * 62, y: 150 + (3 - i) * 134, w: 150 - (3 - i) * 21 }));
  return [...down, ...up];
}

function unetBeat({ json, images }) {
  const { unet } = json.activations;
  const nodes = unetLayout(unet.level_shapes);
  const run = json.unetRun;
  return {
    stage: SCOUT,
    shortTitle: 'The scout: a U-Net',
    headline: 'The scout: a&nbsp;U-Net',
    subtitle: 'It reads seven neighbouring slices and paints the middle one. Going <b>down</b>, it shrinks the image and learns what a nodule looks like. Going <b>up</b>, it brings the detail back and says exactly where.',
    metric: `${count(unet.params)} adjustable weights, trained for ${run.config.epochs} passes on ${count(run.train_samples)} image patches.`,
    notes: 'These are real activations for our nodule, one channel per level. The dashed links are the skip connections: they carry sharp positions across, which the shrunken image has lost. Training uses Dice loss, which rewards overlap and is not fooled by the enormous amount of background. One patch in three contains a nodule, the others are random places, so the network also learns what is not a nodule.',
    draw(d, t) {
      d.text('7 slices in', 30, 28, { size: 22, weight: 500 });
      for (let k = 0; k < 7; k++) {
        d.image(images.unetInput, [k * 96, 0, 96, 96], [30 + k * 12, 40 + (6 - k) * 3, 84]);
      }
      nodes.forEach((node, i) => {
        const [channels, size] = node.shape;
        d.fade(ramp(t, 0.6 + i * 0.4), () => {
          d.image(images.unetMaps, [i * 96, 0, 96, 96], [node.x, node.y, node.w, node.w * 0.76], { smooth: false });
          const below = node.y + node.w * 0.76 + 22;
          d.text(`${channels} × ${size}²`, node.x, below, { size: 18, color: GREY });
        });
      });
      for (let i = 0; i < 4; i++) {
        const [a, b] = [nodes[i], nodes[8 - i]];
        d.fade(ramp(t, 4 + i * 0.12), () => d.line([[a.x + a.w + 12, a.y + a.w * 0.38], [b.x - 12, b.y + b.w * 0.38]], { color: '#59616a', width: 1.5, dash: [6, 6] }));
      }
      d.fade(ramp(t, 4.6), () => {
        d.text('one answer out', 962, 28, { size: 22, weight: 500, align: 'right' });
        d.image(images.unetAnswer, [96, 0, 96, 96], [862, 40, 100]);
        d.bracket(912, 90, 16, { width: 2 });
      });
    },
  };
}

function trainingBeat({ json, images }) {
  const run = json.unetRun;
  const best = run.history[run.best_epoch - 1].val;
  const last = run.history.length;
  const [ball, paint] = [0, 96].map((offset) => createOutline(images.unetAnswer, offset));
  return {
    stage: SCOUT,
    shortTitle: 'Does it paint in the right place?',
    headline: 'Does it paint in the right&nbsp;place?',
    subtitle: `On nodules it never trained on, the scout's paint overlaps the ball with a Dice score of <b>${best['seg/dice'].toFixed(2)}</b>, where 1 is a perfect match. More important for us, it touches <b>${percent(best['seg/hit_rate'])}</b> of the nodules.`,
    metric: `On patches without a nodule it stays silent ${percent(1 - best['seg/false_alarm_rate'])} of the time.`,
    footnote: `Validation patches from ${json.joinedVal.scans} scans, best pass ${run.best_epoch} of ${last}`,
    notes: 'Left: our nodule, with the ball in amber and the scout\'s answer in cyan. Right: overlap on validation patches as training goes on. Dice is twice the shared area divided by the sum of both areas. We save the version with the best validation Dice.',
    draw(d, t) {
      d.image(images.unetInput, [3 * 96, 0, 96, 96], [40, 20, 440]);
      d.fade(ramp(t, 0.8), () => ball.draw(d, { x: 40, y: 20, side: 440, color: AMBER }));
      d.fade(ramp(t, 1.8), () => paint.draw(d, { x: 40, y: 20, side: 440, color: CYAN }));
      d.fade(ramp(t, 0.8), () => { d.dot(530, 60, 8, AMBER); d.text('The ball we made', 552, 68, { size: 24 }); });
      d.fade(ramp(t, 1.8), () => { d.dot(530, 104, 8, CYAN); d.text('What the scout painted', 552, 112, { size: 24 }); });
      const { toX, toY } = drawAxes(d, {
        box: { x: 100, y: 550, w: 800, h: 250 },
        x: { domain: [1, last], scale: (v) => v, ticks: [1, 25, 50, 75, 100].filter((v) => v <= last), format: String },
        y: { domain: [0, 1], ticks: [0, 0.5, 1], format: (v) => v.toFixed(1) },
        xTitle: 'training pass',
        yTitle: 'Dice on validation patches',
      });
      const points = run.history.map((h) => [toX(h.epoch), toY(h.val['seg/dice'])]);
      drawSeries(d, points, ramp(t, 1, 2.6), { color: CYAN, dots: false });
      d.fade(ramp(t, 3.6), () => d.ring(toX(run.best_epoch), toY(best['seg/dice']), 9, { color: INK, width: 3 }));
    },
  };
}

/** The joined system's candidates for our patient, with voxel positions. */
function heroCandidates(json) {
  const { scan, joinedTest } = json;
  const detail = joinedTest.protagonist_scan;
  const [ox, oy, oz] = scan.origin_xyz_mm;
  const [sx, sy, sz] = scan.spacing_xyz_mm;
  const spots = detail.candidates.map(([x, y, z, voxels, prob, score, hit]) => ({
    irc: [(z - oz) / sz, (y - oy) / sy, (x - ox) / sx], voxels, prob, score, hit,
  }));
  return { detail, spots, threshold: joinedTest.headline.threshold };
}

const SWEEP = { start: 1, seconds: 8 };

function sweepBeat({ json }) {
  const { scan, joinedVal } = json;
  const { spots, detail } = heroCandidates(json);
  const scout = joinedVal.unet_only;
  const depth = scan.shape_irc[0];
  const level = (t) => 1 - ramp(t, SWEEP.start, SWEEP.seconds);
  return {
    stage: SCOUT,
    shortTitle: 'Sweep the whole scan',
    headline: 'Sweep the whole scan',
    subtitle: `Now the scout reads all ${depth} slices of our patient. Wherever it paints, touching pixels are joined into one spot. It hands over <b>${detail.candidates_total} spots</b>, with no list to help it.`,
    metric: `On validation scans it reached ${scout.nodules.found} of ${scout.nodules.total} nodules, with about ${scout.fp_per_scan.toFixed(0)} false spots per scan. Too many to show a doctor, and exactly what the judge is for.`,
    notes: 'The bright plane is the slice being read. Spots are real output of the trained network on this scan. The scout is set up to over-report, because a nodule it misses is lost for good, while a false spot can still be rejected in the next step. Compare that with the list from LUNA16: far fewer spots, and we made them ourselves.',
    volume: { ...SCAN_VIEW, pitch: 0.3, distance: 3.3, vessels: 0.5 },
    spin: 0.02,
    animate: (t) => ({ slice: Math.max(0.02, level(t)), sliceAlpha: 0.72 * (1 - ramp(t, SWEEP.start + SWEEP.seconds, 1)) }),
    draw(d, t, { project }) {
      let passed = 0;
      spots.forEach((spot) => {
        if (spot.irc[0] / depth < level(t)) {
          return;
        }
        passed += 1;
        const p = project(spot.irc);
        d.bracket(p.x, p.y, 7, { width: 1.8 });
      });
      d.text(String(passed), 40, 836, { size: 56, weight: 500 });
      d.text('spots marked by the scout', 40, 870, { size: 22, color: GREY });
    },
  };
}

function judgeBeat({ json }) {
  const { spots, detail, threshold } = heroCandidates(json);
  const order = [...spots].sort((a, b) => a.score - b.score);
  const found = detail.nodules.filter((n) => n.found).length;
  const total = detail.nodules.length;
  return {
    stage: EXAM,
    shortTitle: 'The judge clears the room',
    headline: 'The judge clears the&nbsp;room',
    subtitle: `Every spot goes to the judge, which throws out the ones below the line. In this patient, <b>${detail.candidates_total} spots become ${detail.kept}</b>. ${found} of the ${total} annotated nodules are still there, along with ${detail.false_alarms} false alarms.`,
    metric: 'Nobody gave the system a hint. The only input was the scan.',
    notes: `Spots disappear in order of their score, lowest first. Amber rings are kept spots that sit on an annotated nodule. Brackets alone are false alarms. This scan has ${total} annotated nodules, more than most, and it belongs to the test set, so neither network trained on it.`,
    volume: { ...SCAN_VIEW, pitch: 0.12, distance: 3.1 },
    spin: 0.045,
    draw(d, t, { project }) {
      const drop = ramp(t, 1.4, 4.5);
      let left = 0;
      order.forEach((spot, i) => {
        const kept = spot.score > threshold;
        const gone = !kept && i / order.length < drop * 1.02;
        if (gone) {
          return;
        }
        left += 1;
        const p = project(spot.irc);
        d.bracket(p.x, p.y, kept ? mix(7, 12, drop) : 7, { width: kept ? 2.4 : 1.6, color: CYAN });
        d.fade(kept && spot.hit ? ramp(t, 6) : 0, () => d.ring(p.x, p.y, 19, { width: 3 }));
      });
      d.text(String(left), 40, 836, { size: 56, weight: 500 });
      d.text('spots left', 40, 870, { size: 22, color: GREY });
    },
  };
}

function examBeat({ json, images }) {
  const test = json.joinedTest;
  const at = test.headline;
  const scout = test.unet_only.nodules;
  return {
    stage: EXAM,
    shortTitle: 'The exam',
    headline: `From raw scan to answer: ${at.nodules.found}&nbsp;of&nbsp;${at.nodules.total}`,
    subtitle: `Scout and judge together, on ${test.scans} scans neither had seen, with every setting frozen beforehand. They found <b>${at.nodules.found} of ${at.nodules.total} nodules</b> at ${at.fp_per_scan.toFixed(1)} false alarms per scan.`,
    metric: `The scout reached ${scout.found} of the ${scout.total}. The judge then dropped ${scout.found - at.nodules.found} of those while removing ${percent(1 - at.false_alarms / test.unet_only.false_alarms)} of the false spots.`,
    footnote: `Run once, on ${test.created_utc.slice(0, 10)}`,
    notes: `Every tile is a real nodule from the test scans. We wrote the rules for this test before running it: which networks, which way of scoring, which threshold, and what counts as found. A spot counts when it lies inside the nodule's radius, the LUNA16 rule. The largest nodule missed is ${test.failure_case ? `${test.failure_case.diameter_mm.toFixed(1)} mm wide` : 'none'}.`,
    draw(d, t) {
      const flags = test.nodules.map((n) => n.found);
      drawWall(d, { image: images.nodulesTest, meta: json.nodulesTest, flags, box: { x: 20, y: 60, w: 960 }, columns: 15, t });
      d.fade(ramp(t, 1.4), () => {
        d.text(`${at.nodules.found} of ${at.nodules.total}`, 24, 620, { size: 64, weight: 500 });
        d.text('test nodules found', 24, 660, { size: 23, color: GREY });
        d.text(at.fp_per_scan.toFixed(1), 520, 620, { size: 64, weight: 500 });
        d.text('false alarms per scan', 520, 660, { size: 23, color: GREY });
      });
    },
  };
}

function curveBeat({ json }) {
  const { joinedVal, joinedTest } = json;
  const name = joinedTest.selected_variant;
  const [val, test] = [joinedVal, joinedTest].map((report) => report.variants[name].froc);
  const rates = test.points.map((p) => p.fp_per_scan);
  const label = (v) => ({ 0.125: '⅛', 0.25: '¼', 0.5: '½' })[v] || String(v);
  const gap = Math.abs(joinedVal.headline.nodules.recall - joinedTest.headline.nodules.recall);
  return {
    stage: EXAM,
    shortTitle: 'Did it hold up?',
    headline: 'Did it hold up on new&nbsp;scans?',
    subtitle: `Here is the whole system at every strictness level. The solid line is the test, the dashed line is what we saw on validation. At our setting they differ by <b>${(gap * 100).toFixed(0)} percentage points</b>.`,
    metric: `Averaged over the seven levels, the score is ${test.cpm.toFixed(2)} on the test and ${val.cpm.toFixed(2)} on validation.`,
    footnote: 'Our own scoring code, without LUNA16\'s list of excluded findings. Not a leaderboard result.',
    notes: `The average is called CPM and is the LUNA16 summary score. The way of combining classifier scores (${name.replaceAll('_', ' ')}) and the threshold were picked on validation, so the dashed line is slightly flattering by construction. The solid line is the one to believe. Do not compare it directly with the ${json.evalTest.at_chosen_threshold.nodules.found} of ${json.evalTest.at_chosen_threshold.nodules.total} from the judge alone: that result starts from a ready-made list and uses a stricter matching rule.`,
    draw(d, t) {
      const { toX, toY } = drawAxes(d, {
        box: { x: 100, y: 80, w: 780, h: 640 },
        x: { domain: [rates[0], rates[rates.length - 1]], scale: Math.log2, ticks: rates, format: label },
        y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: percent },
        xTitle: 'false alarms per scan (each step doubles)',
        yTitle: 'Nodules found',
      });
      const line = (froc) => froc.points.map((p) => [toX(p.fp_per_scan), toY(p.sensitivity)]);
      drawSeries(d, line(val), ramp(t, 0.5, 1.8), { color: '#aeb6bb', dash: [9, 7], width: 2.5, dots: false });
      drawSeries(d, line(test), ramp(t, 2.2, 2.2), { color: CYAN });
      d.fade(ramp(t, 4.4), () => {
        const at = joinedTest.headline;
        const [x, y] = [toX(at.fp_per_scan), toY(at.nodules.recall)];
        d.bracket(x, y, 20);
        d.text('our setting', x, y + 54, { size: 23, align: 'center' });
        d.line([[560, 610], [610, 610]], { color: CYAN, width: 3.5 });
        d.text(`test, ${joinedTest.scans} scans`, 624, 617, { size: 22 });
        d.line([[560, 648], [610, 648]], { color: '#aeb6bb', width: 2.5, dash: [9, 7] });
        d.text(`validation, ${joinedVal.scans} scans`, 624, 655, { size: 22 });
      });
    },
  };
}

function limitsBeat({ json }) {
  const test = json.joinedTest;
  const at = test.headline.nodules;
  const items = [
    [`It still misses ${at.total - at.found} of ${at.total}.`, 'A missed nodule matters more than a false alarm, and we have both.'],
    ['It has seen one dataset.', 'Other hospitals, scanners and scan settings are untested.'],
    ['It marks spots, not shapes.', 'The outline was learned from balls, so it should not be used to measure size.'],
    ['It does not say what a nodule is.', 'The data has no diagnosis, so the system cannot tell harmless from dangerous.'],
    ['About a hundred test nodules is not many.', 'A handful of different patients would move the result by several points.'],
  ];
  return {
    stage: EXAM,
    shortTitle: 'What we do not claim',
    headline: 'What we do not&nbsp;claim',
    subtitle: 'The result is real, and so are its limits. This is a student research prototype. It is not a diagnostic tool, and no patient should be assessed with it.',
    notes: 'It is better to say these before being asked. If asked what comes next: train on all remaining subsets, use the LIDC radiologist outlines instead of balls, and test on scans from a different source.',
    draw(d, t) {
      items.forEach(([title, detail], i) => {
        d.fade(ramp(t, 0.3 + i * 0.7), () => {
          const y = 110 + i * 150;
          d.line([[40, y - 52], [960, y - 52]], { color: '#23282c', width: 1 });
          d.text(title, 40, y, { size: 34, weight: 500 });
          d.text(detail, 40, y + 40, { size: 23, color: GREY });
        });
      });
    },
  };
}

function endBeat({ json }) {
  const { scan } = json;
  const { spots, detail, threshold } = heroCandidates(json);
  const hits = spots.filter((s) => s.score > threshold && s.hit);
  const hero = scan.nodule;
  const heroFound = detail.nodules.some((n) => n.found && Math.abs(n.diameter_mm - hero.diameter_mm) < 1e-6);
  return {
    stage: EXAM,
    shortTitle: heroFound ? 'Found' : 'The one we were looking for',
    headline: heroFound ? 'Found' : 'Not this one',
    subtitle: heroFound
      ? `${hero.diameter_mm.toFixed(1)} mm, among ${count(scan.voxels_total)} voxels, starting from nothing but the scan.`
      : `The system missed the ${hero.diameter_mm.toFixed(1)} mm nodule we started with, and found others in the same patient.`,
    metric: 'Code, results and this presentation: github.com/AhmedShehab1/pulmonary-nodule-cad',
    footnote: 'LUNA16 (CC BY 4.0), LIDC-IDRI (CC BY 3.0). Pipeline patterns after Stevens, Antiga and Viehmann, Deep Learning with PyTorch. Research prototype, not a diagnostic tool.',
    notes: 'Same scan and same nodule as the opening. The other rings are the other annotated nodules the system found in this patient. Leave this on screen during questions. Press G to jump to any scene.',
    volume: { fade: 1, yaw: 0.3, pitch: 0.08, distance: 3.3, bones: 0.4 },
    spin: 0.05,
    draw(d, t, { project }) {
      hits.forEach((spot, i) => {
        const p = project(spot.irc);
        d.fade(ramp(t, 1 + i * 0.2), () => d.ring(p.x, p.y, 11, { width: 2, color: '#b98a3a' }));
      });
      const p = project(hero.center_irc);
      d.fade(ramp(t, 3), () => {
        d.ring(p.x, p.y, 18, { width: 3.5, dash: heroFound ? null : [6, 5] });
        d.text(`${hero.diameter_mm.toFixed(1)} mm`, p.x + 32, p.y + 8, { size: 26, color: AMBER, weight: 500 });
      });
    },
  };
}

export const createSegmentationBeats = (assets) => [
  listBeat, ballBeat, unetBeat, trainingBeat, sweepBeat, judgeBeat, examBeat, curveBeat, limitsBeat, endBeat,
].map((create) => create(assets));
