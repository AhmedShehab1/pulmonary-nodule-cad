import { drift, ramp } from '../blend.js';
import { seaScale } from '../sets/sea.js';

const count = (n) => Math.round(n).toLocaleString('en-US');

/** Scene 8: the measured benchmark, replayed at real speed. */
function raceScene({ json }) {
  const { cache } = json;
  const slow = cache.uncached_shuffled.ms_per_sample;
  const fast = cache.warm_shuffled_median.ms_per_sample;
  const total = cache.warm_shuffled_median.samples;
  const START = 3.4;
  const clock = (t) => Math.max(0, Math.min(t - START, (total * slow) / 1000));
  const doneSlow = (t) => Math.min(total, Math.floor((clock(t) * 1000) / slow));
  const doneFast = (t) => Math.min(total, Math.floor((clock(t) * 1000) / fast));
  const counters = (t) => [
    { x: 0.105, y: 0.86, text: `${doneSlow(t)} <small>of ${total}</small>`, kind: 'count', alpha: ramp(t, 2.6, 0.5) },
    { x: 0.565, y: 0.86, text: `${doneFast(t)} <small>of ${total}</small>`, kind: 'count', alpha: ramp(t, 2.6, 0.5) },
  ];
  return {
    id: 'race', set: 'race', name: 'Open the scan once', enter: { kind: 'cross', length: 0.7 },
    beats: [
      {
        title: 'Same 200 boxes. Same computer.', caption: 'Left: open the whole scan for every box. Right: cut each box once and keep it.',
        at: 'topright', move: 3, wait: 1.6, sound: 'race', proof: ['cache'],
        // Starts on one box that shows the picture we were just looking at, then pulls back.
        arrive: { all: 1, dist: 0.62, tx: 2.6 + (5 - 9.5) * 0.2, ty: 0.22 + 0.0925 + 4 * 0.2, px: 0.30, py: 0, deck: 0 },
        timing: { all: [1.7, 1.3], deck: [1.6, 1.4], clock: [0, 0], power: [0, 0], dist: [0.25, 2.8], tx: [0.25, 2.8], ty: [0.25, 2.8] },
        pose: (t) => ({ fit: 1, clock: clock(t), dist: 9.2 - drift(t, 0.012), fov: 36, ty: 1.95, py: -0.02, power: 1.9, yaw: drift(t, 0.0015) }),
        tags: counters,
        notes: `This replays our own benchmark in real time: ${slow.toFixed(0)} milliseconds per box on the left, ${fast.toFixed(1)} on the right. Training asks for boxes in random order, so nearly every box needs a different scan opened. The left side needs ${((total * slow) / 1000).toFixed(0)} seconds to finish. Do not wait for it.`,
      },
      {
        title: `${count(cache.speedups.uncached_shuffled_vs_warm)} times faster.`, caption: 'Training needs hundreds of thousands of boxes per run. This is what made it possible on one rented computer.',
        at: 'top', move: 3, sound: 'warm', proof: ['cache'],
        pose: (t) => ({ fit: 1, clock: clock(t + 8), dist: 6.8, fov: 36, tx: 1.9, ty: 1.5, py: -0.14, yaw: -0.28 + drift(t, 0.004), power: 1.9 }),
        notes: `Each saved box takes ${cache.cache_disk.kib_per_candidate.toFixed(0)} KB, stored as compressed 16-bit numbers. An earlier slide claimed a bigger speed-up. It was measured on an older file format that we no longer use, so we measured again and corrected it.`,
      },
    ],
  };
}

/** Scene 9: all scans of the dataset, and the ones that get locked away. */
function hallScene({ json }) {
  const { train, val } = json.summaryBest.data;
  const test = json.evalTest.data;
  return {
    id: 'hall', set: 'hall', name: `${json.scan.dataset_scans} scans`, enter: { kind: 'push', length: 1.4 },
    beats: [
      {
        title: `${json.scan.dataset_scans} scans.`, caption: `${train.series_count} to learn from. ${val.series_count}, in blue, to check ourselves.`,
        at: 'bottom', move: 7, wait: 0.6, sound: 'hall', proof: ['split'],
        arrive: { train: 0.8, val: 0, test: 0, tz: 1.5 },
        pose: (t) => ({ train: 1, val: 1, test: 0.25, tz: -8.5 - drift(t, 0.05), dist: 8, ty: 2.1, fov: 48, py: 0.05 }),
        timing: { train: [0.2, 3.2], val: [2.8, 1.8], test: [3.6, 1.6], tz: [0, 7] },
        notes: 'Every light box shows a real slice from a different scan. The dark ones above are subsets 6 to 8, which we left out to fit disk space and time. We split by scan and never by box, because boxes cut from the same scan look alike. If they landed on both sides, the score would be flattering and wrong.',
      },
      {
        title: `${test.scans} that nobody may open.`, caption: 'The test scans. Our own code refuses to load them during training.',
        at: 'bottom', move: 4.5, sound: 'gate', proof: ['split'],
        pose: (t) => ({ train: 1, val: 1, test: 0, closed: 1, tz: -16.5 - drift(t, 0.02), dist: 8, ty: 2.1, fov: 44, py: 0.05 }),
        timing: { closed: [1.4, 2.4], test: [3.2, 0.6] },
        leave: { pose: { train: 0, val: 0, tz: -17.4 } },
        notes: 'The guard is an error called HeldOutLeakError: if a test scan shows up in training or validation data, the program stops. We wrote it before the first training run. Remember this gate. It opens again later.',
      },
    ],
  };
}

/** Scene 10: a flight through the classifier's real activations. */
function networkScene({ json }) {
  const net = json.activations.classifier;
  const threshold = json.evalTest.chosen_threshold.value;
  return {
    id: 'judge', set: 'network', name: 'The judge', enter: { kind: 'black', length: 1.8 },
    beats: [
      {
        title: 'The judge.', caption: `A small 3D network with ${count(net.params)} adjustable numbers. This is what it computes on our nodule.`,
        at: 'bottom', move: 0.01, sound: 'corridor', proof: ['judge'],
        pose: (t) => ({ wave: Math.min(4.2, Math.max(0, t - 1.5) * 0.42), dist: 3.6, tz: 0.4 - Math.min(9.6, drift(Math.max(0, t - 1.4), 1.05, 14)), yaw: 0.5 * Math.exp(-t / 5), pitch: 0.2 * Math.exp(-t / 5), fov: 50, roll: drift(t, 0.012), links: 0.4 }),
        notes: 'You are flying through the network. First our box, 32 × 48 × 48 voxels. Then four stages: 8, 16, 32 and 64 filters, each stage half the size of the one before. Every little cube is one number the trained network really produced for our nodule. Early stages still look like the lung. Later stages look like nothing to us, but they carry the decision.',
      },
      {
        title: net.score_recorded.toFixed(3), caption: `Its verdict on our nodule. Anything above ${threshold.toFixed(3)} counts as a nodule.`,
        at: 'left', shade: true, size: 'huge', move: 4.5, sound: 'verdict', proof: ['judge'],
        pose: (t) => ({ wave: 5.2, verdict: 1, dist: 4.4, tz: -15 + drift(t, 0.01), fov: 42, px: 0.3, links: 0.3 }),
        timing: { wave: [0, 2.6], verdict: [2, 1.8] },
        leave: { pose: { dist: 1.6, px: 0 } },
        notes: 'Everything ends in a single number between 0 and 1. The line at 0.874 was not picked by us by feel. We will show where it comes from in a moment.',
      },
    ],
  };
}

/** Share of positive suspects a run recognised in its last pass: training data, then new data. */
function finalRecall({ epochs }) {
  const { train, val } = epochs[epochs.length - 1];
  return [train, val].map(({ recall }) => `${(recall * 100).toFixed(1)}%`);
}

/** Scene 11: the wall of validation nodules, from nothing found to the final model. */
function wallScene({ json }) {
  const { evalTrap, evalBalanced, evalVal, summaryBest } = json;
  const trap = evalTrap.at_threshold_0_5;
  const accuracy = trap.accuracy_trap_context.accuracy_pct.toFixed(2);
  const balanced = evalBalanced.at_chosen_threshold.nodules;
  const best = evalVal.at_chosen_threshold.nodules;
  const limit = evalVal.threshold_rule.max_fp_per_scan;
  const [before, after] = [json.curveBalanced, summaryBest].map(finalRecall);
  const view = { dist: 8.6, ty: 2.45, fov: 36, px: 0.36, yaw: -0.30 };
  return {
    id: 'wall', set: 'wall', name: 'The accuracy trap', enter: { kind: 'light', length: 2.0 },
    beats: [
      {
        title: `${accuracy}%`, caption: 'The accuracy of our first network. It sounds finished.',
        at: 'left', size: 'huge', move: 0.01, sound: 'hall', proof: ['trap'],
        pose: (t) => ({ ...view, result: 0, power: 0.55, idle: 0.10, dist: 8.9 - drift(t, 0.03), yaw: -0.36 + drift(t, 0.006) }),
        notes: `Pause here and let them be impressed. This is the network we trained first, on the data exactly as it comes. On the right are all ${trap.nodules.total} nodules of our validation scans, one film each.`,
      },
      {
        title: 'It found none of them.', caption: 'Almost every suspect is harmless, so it learned to always say no.',
        at: 'left', move: 3, sound: 'off', proof: ['trap'],
        pose: (t) => ({ ...view, result: 0, power: 1.3, idle: 0.022, yaw: -0.30 + drift(t, 0.008) }),
        notes: `It scored ${accuracy}% because ${count(evalTrap.data.negatives)} of the ${count(evalTrap.data.candidates)} suspects are not nodules. From here on we never use accuracy again. We count nodules found, and false alarms per scan.`,
      },
      {
        title: `Show it both kinds: ${balanced.found}.`, caption: 'One nodule for every harmless spot. Now it finds some, but it also starts to memorise them.',
        at: 'left', move: 4, sound: 'lights', proof: ['balance'],
        pose: (t) => ({ ...view, result: 1, yaw: -0.22 + drift(t, 0.008) }),
        timing: { result: [0.6, 3.6] },
        notes: `${balanced.found} of ${balanced.total} validation nodules, at no more than ${limit} false alarms per scan. There are only ${summaryBest.data.train.positive_count} positive suspects to train on, so each one is repeated again and again. Press D for the curve that shows the memorising.`,
      },
      {
        title: `Never the same box twice: ${best.found}.`, caption: `Flip it, turn it, stretch it, shift it. ${best.found} of ${best.total}, and it can no longer memorise.`,
        at: 'left', move: 4.5, sound: 'shuffle', proof: ['augment'],
        pose: (t) => ({ ...view, result: 2, flip: 1, yaw: -0.16 + drift(t, 0.008), dist: 8.5 }),
        timing: { result: [0.4, 4.2], flip: [0, 0.01] },
        leave: { pose: { power: 3.2, dist: 5.4, px: 0.1 } },
        notes: `The films turn because that is what we did to the training boxes: every time a box is used, it is flipped, rotated, stretched and shifted at random. It worked: without this, the network recognised ${before[0]} of the positive suspects it had trained on but only ${before[1]} of new ones. With it, ${after[0]} and ${after[1]}. We also tried adding noise. In two repeated runs it made things slightly worse, so we left it out.`,
      },
    ],
  };
}

/** Scene 12: the judge's scores as islands, and the threshold as the water line. */
function seaScene({ json }) {
  const scale = seaScale(json);
  const { evalVal, evalTest } = json;
  const threshold = evalTest.chosen_threshold.value;
  const [low, line] = [scale.heightOf(0.0004), scale.heightOf(threshold)];
  const day = { exposure: 0.9, contrast: 1.28, saturation: 1.25, vignette: 0.3 };
  const level = (t) => low + (line * 1.12 - low) * ramp(t, 1.2, 5.5) - (line * 1.12 - scale.heightOf(0.03)) * ramp(t, 7.4, 4.5) + (line - scale.heightOf(0.03)) * ramp(t, 12.6, 3.4);
  const tally = (at) => {
    const { nodules, others } = scale.above(at);
    return `<b>${nodules}</b> nodules&emsp;<b>${others}</b> false alarms`;
  };
  const final = scale.above(line);
  return {
    id: 'sea', set: 'sea', name: 'Where to draw the line', enter: { kind: 'light', length: 2.2 },
    beats: [
      {
        title: 'Every suspect gets a score.', caption: `Each column is one of our patient's ${evalTest.protagonist.candidates_total} suspects. The higher it stands, the more the judge believes it is a nodule.`,
        at: 'top', tone: 'dark', move: 6, wait: 0.9, grade: day, sound: 'sea', proof: ['line'],
        arrive: { rise: 0, dist: 8.6 },
        pose: (t) => ({ level: low * 0.6, rise: 1, dist: 7.4, yaw: 0.30 + drift(t, 0.012), pitch: 0.15, ty: 0.95, fov: 36, py: -0.10, sunTurn: 32, sunHeight: 8 }),
        timing: { rise: [0.8, 5] },
        notes: 'You are looking at our patient from the feet: the two groups are the two lungs. The heights are the judge\'s real scores, on a logarithmic scale because most of them are far below one percent.',
      },
      {
        title: 'Where do you draw the line?', caption: 'What stands above the water is reported. Raise it and you lose nodules. Lower it and false alarms come back.',
        at: 'top', tone: 'dark', move: 4, grade: day, sound: 'tide', proof: ['line'],
        pose: (t) => ({ level: level(t), caps: 1, dist: 6.6, yaw: 0.52 + drift(t, 0.012), pitch: 0.17, ty: 1.25, fov: 36, py: -0.22, sunTurn: 32, sunHeight: 8 }),
        timing: { level: [0, 0.6] },
        tags: (t) => [{ x: 0.05, y: 0.92, text: tally(level(t)), kind: 'tally light', alpha: ramp(t, 1, 0.8) }],
        notes: 'Amber caps are the true nodules. Let the water move once. There is no perfect level: every choice trades missed nodules against false alarms. Press D for the full curve on the validation scans.',
      },
      {
        title: 'We drew it once.', caption: `At ${threshold.toFixed(3)}, where the validation scans gave ${evalVal.threshold_rule.max_fp_per_scan} false alarms each. Then we never moved it again.`,
        at: 'top', tone: 'dark', move: 4, grade: day, sound: 'warm', proof: ['line'],
        pose: (t) => ({ level: line, caps: 1, dist: 5.4, yaw: 0.72 + drift(t, 0.012), pitch: 0.15, ty: 1.72, fov: 36, py: -0.10, sunTurn: 32, sunHeight: 8 }),
        leave: { pose: { sunHeight: -7 }, grade: { exposure: 0.35, warmth: 0.6 } },
        tags: (t) => [{ x: 0.05, y: 0.92, text: `<b>${final.nodules}</b> nodules&emsp;<b>${final.others}</b> false alarms`, kind: 'tally light', alpha: ramp(t, 0.2, 0.6) }],
        notes: `In our patient ${final.nodules} nodules stay above the water, together with ${final.others} false alarms. Fixing the line before the test is what makes the test honest: we cannot adjust it afterwards to look better.`,
      },
    ],
  };
}

/** Scene 13: the gate opens, once. */
function testScene({ json }) {
  const { evalTest } = json;
  const at = evalTest.at_chosen_threshold;
  const missed = at.nodules.total - at.nodules.found;
  return {
    id: 'test', set: 'hall', name: 'The gate opens', enter: { kind: 'cross', length: 2.6 },
    beats: [
      {
        title: 'Then we opened the gate.', caption: `${evalTest.data.scans} scans the judge had never seen. One try.`,
        at: 'bottom', move: 6.5, sound: 'open', proof: ['test'],
        arrive: { train: 0.35, val: 0.35, test: 0, closed: 1, seal: 1, tz: -15.5 },
        pose: (t) => ({ train: 0.35, val: 0.35, test: 1, closed: 0, tz: -18.6 - drift(t, 0.02), dist: 8, ty: 2.1, fov: 44, py: 0.16 }),
        timing: { closed: [1.2, 3], test: [2.2, 3], tz: [0, 7] },
        notes: `We ran the test exactly once, on ${evalTest.created_utc.slice(0, 10)}. The network and the line were already fixed.`,
      },
      {
        title: `${at.nodules.found} of ${at.nodules.total}`, caption: `${at.fp_per_scan.toFixed(1)} false alarms per scan. The list of suspects held only ${at.nodules.v2_ceiling} of the nodules, so ${at.nodules.v2_ceiling} was the best any judge could do.`,
        at: 'left', size: 'big', move: 4, sound: 'verdict', proof: ['test', 'miss'],
        leave: { pose: { test: 0, train: 0, val: 0 } },
        pose: (t) => ({ train: 0.12, val: 0.12, test: 1, closed: 0, tz: -20.6 - drift(t, 0.01), dist: 8.0, ty: 2.4, fov: 44, py: 0.12, px: 0.42, power: 1.1 }),
        notes: `It missed ${missed}. Press D twice to see one of them, chosen by a rule we wrote before the test. The result is a little better than on validation. With about a hundred nodules that is normal variation, not a sign of anything clever.`,
      },
    ],
  };
}

export const judgeScenes = (assets) => [raceScene, hallScene, networkScene, wallScene, seaScene, testScene].map((create) => create(assets));
