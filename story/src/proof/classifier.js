import { AMBER, CYAN, GREY, INK, count, mix, ramp } from './diagram.js';
import { drawAxes, drawScore, drawSeries, drawWall, percent, percent1 } from './charts.js';

const WALL = { x: 40, y: 20, w: 920 };
const BLOCK_NOTE = 'two 3 × 3 × 3 convolutions, then halve the size';

const flagsOf = (json, evaluation) => json.nodulesVal.found_by_run[evaluation.checkpoint.run_name];

function networkBeat({ json, images }) {
  const net = json.activations.classifier;
  const shapes = net.block_shapes;
  const threshold = json.evalTest.chosen_threshold.value;
  return {
    id: 'judge',
    shortTitle: 'The judge: a small 3D network',
    headline: 'The judge: a small 3D&nbsp;network',
    subtitle: 'The box goes through four stages. Each one looks for richer patterns and halves the size, until a few numbers remain. They become one score: how likely is this a nodule?',
    metric: `${count(net.params)} adjustable weights. It outputs ${net.score_recorded.toFixed(3)} for our nodule, and anything above ${threshold.toFixed(3)} counts as a nodule.`,
    notes: 'These are real activations of our trained network on our nodule, not drawings. Each row shows six of the channels, middle slice. Early stages react to edges and vessels, later stages keep only a coarse summary. The class is NoduleClassifier3D in classifier.py. All convolutions are 3D, so the network sees whether a bright spot continues into the next slice, as a vessel does, or ends, as a nodule does.',
    draw(d, t) {
      d.tile({ image: images.crop, columns: 8, size: 48 }, 16, [30, 10, 130]);
      d.ring(95, 75, 20, { width: 2.5 });
      d.text('Input box', 190, 62, { size: 26, weight: 500 });
      d.text('32 × 48 × 48 voxels', 190, 94, { size: 21, color: GREY });
      shapes.forEach(([channels, ...size], i) => {
        const y = 170 + i * 150;
        d.fade(ramp(t, 0.7 + i * 0.9), () => {
          for (let k = 0; k < net.maps; k++) {
            d.image(images.classifierMaps, [k * net.tile, i * net.tile, net.tile, net.tile], [30 + k * 106, y, 100, 100], { smooth: false });
          }
          d.text(`${channels} maps of ${size.join(' × ')}`, 690, y + 46, { size: 25, weight: 500 });
          d.text(i ? 'same again' : BLOCK_NOTE.split(', ')[0], 690, y + 78, { size: 19, color: GREY });
          d.line([[80, y - 26], [80, y - 8]], { color: GREY });
        });
      });
      d.fade(ramp(t, 4.6), () => {
        d.arrow([80, 728], [80, 782], { color: GREY });
        const width = 560;
        d.rect([30, 800, width, 38], { fill: '#171a1d' });
        d.rect([30, 800, width * net.score_recorded * ramp(t, 4.8, 1.2), 38], { fill: AMBER });
        d.line([[30 + width * threshold, 788], [30 + width * threshold, 850]], { color: INK, width: 3 });
        d.text(net.score_recorded.toFixed(3), 30 + width + 24, 830, { size: 34, weight: 600 });
        d.text('nodule', 30 + width + 120, 830, { size: 26, color: GREY });
      });
    },
  };
}

function drawCount(d, nodules, x, y) {
  d.text(`${nodules.found} of ${nodules.total}`, x, y, { size: 56, weight: 500 });
  d.text('validation nodules found', x, y + 40, { size: 23, color: GREY });
}

function trapBeat({ json, images }) {
  const trap = json.evalTrap;
  const at = trap.at_threshold_0_5;
  const accuracy = at.accuracy_trap_context.accuracy_pct.toFixed(2);
  return {
    id: 'trap',
    shortTitle: '99.76% accurate, and useless',
    headline: `${accuracy}% accurate, and it found&nbsp;nothing`,
    subtitle: `Our first network learned a shortcut. Almost every suspect is harmless, so it answered “harmless” every time. That is right ${accuracy}% of the time, and it <b>misses every nodule</b>.`,
    metric: 'From here on we count nodules found and false alarms per scan. Accuracy is never a headline again.',
    notes: `These are all ${at.nodules.total} annotated nodules in our ${trap.data.scans} validation scans, each shown as its real CT patch. A dashed ring means missed. This is the unbalanced baseline: ${count(trap.data.candidates)} suspects, only ${trap.data.positives} of them positive. Even when we allow four false alarms per scan, it still finds none.`,
    draw(d, t) {
      drawWall(d, { image: images.nodulesVal, meta: json.nodulesVal, flags: flagsOf(json, trap), box: WALL, columns: 11, t });
      d.fade(ramp(t, 0.8), () => drawCount(d, at.nodules, 40, 690));
    },
  };
}

function recallChart(d, t, curve) {
  const { epochs } = curve;
  const last = epochs.length;
  const { toX, toY } = drawAxes(d, {
    box: { x: 560, y: 660, w: 380, h: 150 },
    x: { domain: [1, last], scale: (v) => v, ticks: [1, Math.round(last / 2), last], format: String },
    y: { domain: [0, 1], ticks: [0, 0.5, 1], format: percent },
    xTitle: 'passes over the training data',
    yTitle: 'Positive suspects recognised',
  });
  const series = (split) => epochs.map((e) => [toX(e.epoch), toY(e[split].recall)]);
  const progress = ramp(t, 2.4, 2);
  drawSeries(d, series('train'), progress, { color: '#aeb6bb', dots: false });
  drawSeries(d, series('val'), progress, { color: CYAN, dash: [8, 5], dots: false });
  d.fade(ramp(t, 4.2), () => {
    d.text('training', toX(last) + 8, toY(epochs[last - 1].train.recall) + 6, { size: 18 });
    d.text('validation', toX(last) + 8, toY(epochs[last - 1].val.recall) + 6, { size: 18 });
  });
}

function balanceBeat({ json, images }) {
  const run = json.evalBalanced;
  const at = run.at_chosen_threshold.nodules;
  const { epochs } = json.curveBalanced;
  const last = epochs[epochs.length - 1];
  return {
    id: 'balance',
    shortTitle: 'Show it both kinds equally',
    headline: 'Show it both kinds equally',
    subtitle: `We fed the network one nodule for every harmless spot. It started finding nodules: <b>${at.found} of ${at.total}</b>. But the same few nodules came round again and again, and it began to memorise them.`,
    metric: `By the end it recognised ${percent1(last.train.recall)} of the training positives and ${percent1(last.val.recall)} of the new ones.`,
    footnote: `At no more than ${run.threshold_rule.max_fp_per_scan} false alarms per scan`,
    notes: `The chart is the evidence of memorising: training recall goes to ${percent1(last.train.recall)}, validation recall falls away from it. There are only ${json.summaryBest.data.train.positive_count} positive suspects in training, so with one-to-one sampling each is repeated many times per pass.`,
    draw(d, t) {
      drawWall(d, { image: images.nodulesVal, meta: json.nodulesVal, flags: flagsOf(json, run), box: { ...WALL, w: 880 }, columns: 11, t });
      d.fade(ramp(t, 1.2), () => drawCount(d, at, 40, 690));
      d.fade(ramp(t, 2), () => recallChart(d, t, json.curveBalanced));
    },
  };
}

/** The augmentation at second `t`: a new random-looking but repeatable transform every beat. */
function wobble(t, config) {
  const k = Math.floor(t / 1.1);
  const p = ramp((t / 1.1) % 1, 0, 0.45);
  const pick = (seed) => {
    const v = Math.sin((k + seed) * 78.233) * 43758.5453;
    return v - Math.floor(v);
  };
  const before = (seed) => {
    const v = Math.sin((k - 1 + seed) * 78.233) * 43758.5453;
    return v - Math.floor(v);
  };
  const value = (seed) => mix(before(seed), pick(seed), p);
  const scale = config.augment_scale ?? 0.2;
  return {
    angle: value(1) * Math.PI * 2,
    sx: 1 + scale * (value(2) * 2 - 1),
    sy: 1 + scale * (value(3) * 2 - 1),
    dx: (config.augment_offset ?? 0.1) * (value(4) * 2 - 1),
    dy: (config.augment_offset ?? 0.1) * (value(5) * 2 - 1),
  };
}

function augmentBeat({ json, images }) {
  const run = json.evalVal;
  const at = run.at_chosen_threshold.nodules;
  const before = json.evalBalanced.at_chosen_threshold.nodules;
  const { config, epochs } = json.summaryBest;
  const last = epochs[epochs.length - 1];
  const foundIn = (key) => json[key].at_chosen_threshold.nodules.found;
  return {
    id: 'augment',
    shortTitle: 'Never the same box twice',
    headline: 'Never show it the same box&nbsp;twice',
    subtitle: `The fix for memorising: every time a box is used, it is flipped, turned, stretched and shifted at random. A nodule is still a nodule upside down. Found nodules rose from ${before.found} to <b>${at.found} of ${at.total}</b>.`,
    metric: `By the end it recognised ${percent1(last.train.recall)} of the training positives and ${percent1(last.val.recall)} of the new ones, so the gap from before has almost closed.`,
    footnote: `At no more than ${run.threshold_rule.max_fp_per_scan} false alarms per scan`,
    notes: `The patch on the lower left is our real nodule being transformed the way training does it: flips on all three axes, rotation in the slice plane, up to 20% stretch per axis and up to 10% shift. The final training run lasted ${config.epochs} passes and the best version came from pass ${json.summaryBest.best.epoch}. We also tried adding random noise, with two seeds each, and left it out because it made things slightly worse: ${foundIn('evalNoise1')} and ${foundIn('evalNoise2')} nodules with noise, ${foundIn('evalPlain1')} and ${foundIn('evalPlain2')} without.`,
    draw(d, t) {
      drawWall(d, { image: images.nodulesVal, meta: json.nodulesVal, flags: flagsOf(json, run), box: { ...WALL, w: 880 }, columns: 11, t });
      const w = wobble(t, config);
      d.clipRect([40, 640, 210, 210], () => {
        d.transformed(145 + w.dx * 105, 745 + w.dy * 105, w, () => d.tile({ image: images.crop, columns: 8, size: 48 }, 16, [-130, -130, 260]));
      });
      d.rect([40, 640, 210, 210], { color: '#4a5157', width: 1 });
      d.fade(ramp(t, 1.2), () => drawCount(d, at, 300, 730));
    },
  };
}

function tradeoffBeat({ json }) {
  const { evalVal, evalTest } = json;
  const rate = (point) => [point.target_fp_per_scan, point.nodule_recall];
  const chosen = evalVal.at_chosen_threshold;
  const low = evalVal.froc[0];
  const high = evalVal.froc[evalVal.froc.length - 1];
  return {
    id: 'line',
    shortTitle: 'More nodules, more false alarms',
    headline: 'Every extra nodule costs false&nbsp;alarms',
    subtitle: 'The network gives a score, and we choose where to draw the line. A lower line finds more nodules and raises more false alarms. We fixed it at <b>4 false alarms per scan</b>, using validation scans only, and never moved it again.',
    metric: `On validation: ${low.nodules_found} of ${chosen.nodules.total} nodules at half a false alarm per scan, ${high.nodules_found} at eight.`,
    notes: `This is a FROC curve, the standard way to judge detectors. The dot is the operating point: threshold ${evalVal.chosen_threshold.value.toFixed(3)}, ${chosen.nodules.found} of ${chosen.nodules.total} nodules. Choosing the threshold on validation and freezing it is what makes the test result in the next scene honest. The highest possible value here is ${chosen.nodules.v2_ceiling} of ${chosen.nodules.total}, because the suspect list itself misses ${chosen.nodules.total - chosen.nodules.v2_ceiling}.`,
    footnote: `${evalTest.data.scans} test scans stay locked at this point`,
    draw(d, t) {
      const ticks = evalVal.froc.map((p) => p.target_fp_per_scan);
      const { toX, toY } = drawAxes(d, {
        box: { x: 100, y: 80, w: 830, h: 640 },
        x: { domain: [ticks[0], ticks[ticks.length - 1]], scale: Math.log2, ticks, format: String },
        y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: percent },
        xTitle: 'false alarms per scan (each step doubles)',
        yTitle: 'Validation nodules found',
      });
      const ceiling = chosen.nodules.v2_ceiling / chosen.nodules.total;
      d.line([[toX(ticks[0]), toY(ceiling)], [toX(8), toY(ceiling)]], { color: AMBER, width: 1.5, dash: [8, 6] });
      d.text('best possible with this suspect list', toX(ticks[0]) + 4, toY(ceiling) + 28, { size: 20, color: GREY });
      const points = evalVal.froc.map(rate).map(([x, y]) => [toX(x), toY(y)]);
      drawSeries(d, points, ramp(t, 0.6, 2.4), { color: CYAN });
      d.fade(ramp(t, 3.2), () => {
        const [x, y] = [toX(chosen.fp_per_scan), toY(chosen.nodules.recall)];
        d.bracket(x, y, 20);
        d.line([[x, y + 28], [x, toY(0)]], { color: CYAN, width: 1.5, dash: [5, 5] });
        d.text('we stop here', x - 16, y + 176, { size: 26, weight: 500, align: 'right' });
        d.text(`${chosen.nodules.found} of ${chosen.nodules.total}`, x - 16, y + 208, { size: 23, color: GREY, align: 'right' });
      });
    },
  };
}

function verdictBeat({ json, images }) {
  const { evalTest } = json;
  const at = evalTest.at_chosen_threshold;
  const hero = evalTest.protagonist.act1_nodule;
  return {
    id: 'test',
    shortTitle: 'The locked test',
    headline: `The locked test: ${at.nodules.found} of ${at.nodules.total}`,
    subtitle: `We opened the ${evalTest.data.scans} test scans once. With the line fixed in advance, the judge found <b>${at.nodules.found} of ${at.nodules.total} nodules</b>, at ${at.fp_per_scan.toFixed(1)} false alarms per scan. Our nodule was one of them.`,
    metric: `The suspect list contains only ${at.nodules.v2_ceiling} of the ${at.nodules.total}, so no judge could have done better than ${at.nodules.v2_ceiling}.`,
    notes: `Each dot is one test nodule. The test recall (${percent(at.nodules.recall)}) is higher than validation (${percent(json.evalVal.at_chosen_threshold.nodules.recall)}). With about a hundred nodules per set that is ordinary variation, not a sign that the test was easier or that we did something clever. It ran once, on ${evalTest.created_utc.slice(0, 10)}, and has not been repeated.`,
    draw(d, t) {
      d.tile({ image: images.crop, columns: 8, size: 48 }, 16, [40, 30, 380]);
      d.fade(ramp(t, 2.6), () => d.ring(230, 220, 62, { width: 4 }));
      d.text(`Our nodule, ${hero.diameter_mm.toFixed(1)} mm`, 40, 446, { size: 24, weight: 500 });
      const meter = drawScore(d, { x: 520, y: 30, h: 380, score: hero.max_score, threshold: at.threshold, t });
      d.fade(ramp(t, 2.6), () => {
        d.text(hero.max_score.toFixed(3), 610, meter.top - 6, { size: 38, weight: 600 });
        d.text('found', 720, meter.top - 6, { size: 26, color: GREY });
      });
      for (let i = 0; i < at.nodules.total; i++) {
        const x = 58 + (i % 21) * 43;
        const y = 540 + Math.floor(i / 21) * 43;
        const found = i < at.nodules.found;
        d.ring(x, y, 13, { color: '#59616a', width: 1.5, dash: found ? null : [4, 4] });
        d.fade(found ? ramp(t, 3.4 + i * 0.014, 0.3) : 0, () => d.dot(x, y, 14, AMBER));
      }
      d.fade(ramp(t, 4.6), () => d.text(`${at.nodules.found} found, ${at.nodules.total - at.nodules.found} missed`, 40, 790, { size: 26, weight: 500 }));
    },
  };
}

function missBeat({ json, images }) {
  const { evalTest } = json;
  const failure = evalTest.failure_case;
  const cases = [
    { image: images.heroCenter, score: evalTest.protagonist.act1_nodule.max_score, label: 'Found', size: evalTest.protagonist.act1_nodule.diameter_mm, dash: null, y: 20 },
    { image: images.failureCenter, score: failure.max_score, label: 'Missed', size: failure.diameter_mm, dash: [10, 8], y: 460 },
  ];
  return {
    id: 'miss',
    shortTitle: 'One it missed',
    headline: 'One it missed',
    subtitle: `This nodule is ${failure.diameter_mm.toFixed(1)} mm wide. The judge gave it <b>${failure.max_score.toFixed(2)}</b>, well below the line, so the system would have stayed silent.`,
    metric: 'We chose this example by a rule written before the test: the largest nodule the judge had in its list and still missed.',
    notes: 'Bright tissue sits right next to this nodule in part of the box. That may have distracted the network, but we have not tested it, so we only say what we can see. Showing a miss chosen by a fixed rule matters: otherwise we would be tempted to pick an excusable one.',
    draw(d, t) {
      cases.forEach((item, i) => {
        d.fade(ramp(t, 0.2 + i * 1.6), () => {
          d.image(item.image, [0, 0, item.image.width, item.image.height], [40, item.y, 380]);
          d.ring(230, item.y + 190, 66, { width: 4, dash: item.dash });
          drawScore(d, { x: 520, y: item.y, h: 380, score: item.score, threshold: failure.threshold, t, start: 0.6 + i * 1.6 });
          d.text(item.label, 700, item.y + 250, { size: 34, weight: 500 });
          d.text(`score ${item.score.toFixed(3)}`, 700, item.y + 288, { size: 24, color: GREY });
          d.text(`${item.size.toFixed(1)} mm`, 700, item.y + 320, { size: 24, color: GREY });
        });
      });
    },
  };
}

export const classifierProofs = (assets) => [
  networkBeat, trapBeat, balanceBeat, augmentBeat, tradeoffBeat, verdictBeat, missBeat,
].map((create) => create(assets));
