import { drift, ramp } from '../blend.js';
import { judgeInWords } from '../../judges.js';
import { ANSWER_SPOT, levelSpot } from '../sets/valley.js';

const count = (n) => Math.round(n).toLocaleString('en-US');
const LUNGS = { vessels: 1, haze: 1, glow: 0.16, ambient: 0.55, key: 1.25, fly: 1 };
const TOP = 1.5; // the light sheet passes the whole scan, from just above the first slice
const BOTTOM = -1.5; // to just below the last one
const sheetAt = (y) => Math.min(1.48, Math.max(y, -1.48)); // the sheet stays inside the scan and fades there

/** What three equal trainings of the scout showed, and what we made of them. */
function scoutStory({ scoutDecember, scoutSeed0, scoutSeed1 }) {
  const runs = [scoutDecember, scoutSeed0, scoutSeed1].map((report) => report.unet_only.nodules);
  const [first, second, third] = runs.map((nodules) => nodules.found);
  return `We trained it three times with exactly the same settings, and the runs reached ${first}, ${second} and ${third} of the ${runs[0].total} validation nodules. Luck matters that much. We kept the best one, by a rule written down before the test. That flatters its validation numbers a little, so only the test counts.`;
}

/** The scout's spots in our patient, and what the judge keeps. */
export function patientNumbers({ joinedTest }) {
  const scan = joinedTest.protagonist_scan;
  return {
    spots: scan.candidates_total, kept: scan.kept, alarms: scan.false_alarms,
    found: scan.nodules.filter((n) => n.found).length, nodules: scan.nodules.length,
  };
}

/** Scene 3: both networks in twenty seconds, on the real patient. */
export function planScene({ json }) {
  const ours = patientNumbers(json);
  return {
    id: 'plan', set: 'chest', name: 'A scout and a judge',
    beats: [
      {
        title: 'First, a scout.', caption: 'It reads the whole scan and marks everything that looks suspicious.',
        at: 'left', move: 4.5, sound: 'sweep', proof: ['plan'],
        pose: (t) => ({ ...LUNGS, spots: 1, sheetY: sheetAt(TOP + (BOTTOM - TOP) * ramp(t, 2.6, 4.6)), sheetYOn: 1 - ramp(t, 7.0, 0.8), sweep: TOP + (BOTTOM - TOP) * ramp(t, 2.6, 4.6), dist: 6.0, yaw: -0.42 + drift(t, 0.03), pitch: 0.08, px: 0.25 }),
        timing: { sheetY: [0, 0], sweep: [0, 0], sheetYOn: [0.01, 0.5], spots: [0, 0.1], nodule: [0, 1.5], lamp: [0, 1.5], aperture: [0, 1.5] },
        notes: 'This is the plan of the whole system, shown on our patient with real results. The scout is a U-Net. It must not miss anything, so it is allowed to mark too much.',
      },
      {
        title: 'Then, a judge.', caption: 'It looks closely at every mark and decides: nodule, or not.',
        at: 'left', move: 4, sound: 'drop', proof: ['plan'],
        pose: (t) => ({ ...LUNGS, spots: 1, sweep: BOTTOM - 1, drop: ramp(t, 0.6, 3), ring: ramp(t, 3.6, 1), dist: 4.9, yaw: -0.2 + drift(t, 0.03), pitch: 0.12, px: 0.25 }),
        timing: { drop: [0, 0], ring: [0, 0], sweep: [0, 0.2] },
        notes: `The judge is a small 3D network. Here it went from ${ours.spots} marks to ${ours.kept}. We built the judge first, because the dataset comes with a ready-made list of marks to train it on. So that is the order of this story: the data, then the judge, then the scout, then both together.`,
      },
    ],
  };
}

function darkScene() {
  return {
    id: 'dark', set: 'chest', name: 'A new patient has no list', enter: { kind: 'cross', length: 2.4 },
    beats: [
      {
        title: 'A new patient has no list.', caption: 'So far the judge only looked where a file told it to look. Outside the dataset, there is no file.',
        at: 'left', move: 6, wait: 1.4, sound: 'out', proof: ['plan'],
        arrive: { suspects: 1 },
        pose: (t) => ({ ...LUNGS, rest: 0.6, ambient: 0.3, key: 0.55, glow: 0.07, suspects: 1 - ramp(t, 2.2, 3.4), dist: 4.9, yaw: 0.5 + drift(t, 0.02), pitch: 0.1, px: 0.25 }),
        timing: { suspects: [0, 0], rest: [2, 4], ambient: [2, 4], key: [2, 4], glow: [2, 4] },
        notes: 'This is the turning point. Everything until now depended on the list that comes with the dataset. For a real new patient that list does not exist, and our good result would be worth nothing. We need something that writes the list.',
      },
    ],
  };
}

function ballScene({ json }, { hero }) {
  const { nodule } = json.scan;
  const macro = { ...LUNGS, tx: hero.x, ty: hero.y, tz: hero.z, fov: 34, px: 0.22, aperture: 0.03, nodule: 1 };
  return {
    id: 'balls', set: 'chest', name: 'Nobody drew the outlines',
    beats: [
      {
        title: 'Nobody drew the outlines.', caption: 'To train a scout, every pixel needs a right answer. The data only gives a centre and a width.',
        at: 'left', move: 6.5, sound: 'dive', proof: ['balls'],
        pose: (t) => ({ ...macro, lamp: 0.08, dist: 0.36 - drift(t, 0.0008), yaw: -2.0 + drift(t, 0.012), pitch: 0.12 }),
        timing: { nodule: [2.6, 2], aperture: [3, 3], lamp: [3.5, 2] },
        notes: 'Segmentation means deciding for every pixel: nodule or not. For that we need a drawn outline of every nodule, and LUNA16 does not have them.',
      },
      {
        title: 'So we made balls.', caption: `A ball ${nodule.diameter_mm.toFixed(1)} mm wide, in the right place. The scout learns from balls, not from a doctor's outline.`,
        at: 'left', move: 4, sound: 'glass', proof: ['balls'],
        pose: (t) => ({ ...macro, lamp: 0.10, ball: 1, dist: 0.32 - drift(t, 0.0008), yaw: -1.8 + drift(t, 0.012), pitch: 0.12 }),
        timing: { ball: [0.6, 1.8] },
        leave: { pose: { dist: 0.10, px: 0 } },
        notes: 'Say this openly, it is the weak point of the segmentation. The real nodule is not a perfect ball, as you can see. For our purpose it is enough, because the scout only has to say where to look. It should not be used to measure a nodule.',
      },
    ],
  };
}

function valleyScene({ json }) {
  const { unet } = json.activations;
  const run = json.unetRun;
  const start = levelSpot(0);
  const floor = levelSpot(4);
  const end = levelSpot(8);
  return {
    id: 'valley', set: 'valley', name: 'The scout', enter: { kind: 'light', length: 1.9 },
    beats: [
      {
        title: 'Down, to learn what.', caption: `The scout is a U-Net with ${count(unet.params)} adjustable numbers. It shrinks the picture and keeps the meaning.`,
        at: 'bottom', move: 0.01, sound: 'corridor', proof: ['scout'],
        pose: (t) => {
          const p = ramp(t, 1, 8);
          return { wave: Math.min(5.2, Math.max(0, t - 1) * 0.68), tx: start.x - 0.5 + (floor.x - start.x - 0.4) * p, ty: start.y - 0.75 + (floor.y - start.y + 1.35) * p, dist: 7.6 - 1.4 * p, yaw: 0.40 - 0.16 * p, pitch: 0.12, fov: 40, py: 0.14 };
        },
        notes: 'These panes are the real activations of our trained network on our nodule\'s slice. It takes seven neighbouring slices in. Every step down halves the picture and doubles the number of filters: it loses the exact position but gains an idea of what it is looking at.',
      },
      {
        title: 'Up, to remember where.', caption: 'The beams carry the sharp details across, so it can point at the exact spot.',
        at: 'bottom', move: 7, sound: 'warm', proof: ['scout', 'overlap'],
        pose: (t) => ({ wave: Math.min(11, 5.2 + Math.max(0, t - 0.4) * 0.85), tx: end.x - 1.3, ty: end.y - 0.75, dist: 8.2, yaw: -0.42 + drift(t, 0.006), pitch: 0.10, fov: 40, py: 0.12, px: 0.1 }),
        timing: { wave: [0, 0.2] },
        tags: (t) => [{ world: ANSWER_SPOT, text: 'our nodule', kind: 'cyan above', alpha: ramp(t, 7.4, 0.8) }],
        leave: { pose: { tx: end.x + 1.9, ty: end.y, dist: 1.2, yaw: 0, px: 0, py: 0 } },
        notes: `At the far end is its answer for this slice: one small bright spot. It was trained for ${run.config.epochs} passes on ${count(run.train_samples)} patches, one third with a nodule and two thirds at random places. ${scoutStory(json)} Press D twice to see how well it matches the balls.`,
      },
    ],
  };
}

function sweepScene({ json }) {
  const ours = patientNumbers(json);
  const val = json.joinedVal.unet_only;
  const LENGTH = 8;
  const height = (t) => TOP + (BOTTOM - TOP) * ramp(t, 1.8, LENGTH);
  const marks = json.joinedTest.protagonist_scan.candidates.map((c) => c[2]).sort((a, b) => b - a);
  const { origin_xyz_mm: origin, spacing_xyz_mm: spacing, shape_irc: shape } = json.scan;
  const zAt = (y) => ((y / 1.4875 + 1) / 2) * shape[0] * spacing[2] + origin[2];
  const passed = (t) => marks.filter((z) => z >= zAt(height(t))).length;
  return {
    id: 'sweep', set: 'chest', name: 'It reads the whole scan', enter: { kind: 'push', length: 1.6 },
    beats: [
      {
        title: 'Now it reads the whole scan.', caption: `Slice by slice, with no list to help. On validation scans it reached ${val.nodules.found} of ${val.nodules.total} nodules.`,
        at: 'left', move: 3, stillAt: 11.5, sound: 'sweep', proof: ['overlap'],
        pose: (t) => ({ ...LUNGS, spots: 1, sheetY: sheetAt(height(t)), sheetYOn: 1.1 * (1 - ramp(t, 1.8 + LENGTH, 0.8)), sweep: height(t), dist: 5.9, yaw: 0.40 + drift(t, 0.025), pitch: 0.08, px: 0.27 }),
        timing: { sheetY: [0, 0], sweep: [0, 0], sheetYOn: [0, 0.8] },
        tags: (t) => [{ x: 0.05, y: 0.9, text: `<b>${passed(t)}</b> spots marked`, kind: 'tally light over', alpha: ramp(t, 1.6, 0.6) }],
        notes: `The light sheet shows the real slice it is reading. Every bracket is a real output for this patient, who belongs to the test set. It marks about ${val.fp_per_scan.toFixed(0)} wrong spots per scan. That sounds terrible, and it is on purpose: a nodule the scout misses is gone for good, a wrong spot can still be thrown out. If someone asks why some marks lie outside the lungs: the scout reads whole slices, and we never told it where the lungs are.`,
      },
    ],
  };
}

function clearScene({ json }) {
  const ours = patientNumbers(json);
  const total = json.joinedTest.protagonist_scan.candidates.length;
  const share = ours.found === ours.nodules ? `All ${ours.nodules} of this patient's nodules` : `${ours.found} of this patient's ${ours.nodules} nodules`;
  const left = (t) => Math.max(ours.kept, Math.round(total * (1 - Math.min(1, ramp(t, 1.2, 5) * 1.02))));
  return {
    id: 'clear', set: 'chest', name: 'The judge clears the room',
    beats: [
      {
        title: 'And the judge clears the room.', caption: `${ours.spots} spots become ${ours.kept}. ${share} are among them, with ${ours.alarms} false alarms.`,
        at: 'left', move: 7, sound: 'drop', proof: ['exam'],
        pose: (t) => ({ ...LUNGS, spots: 1, sweep: BOTTOM - 1, drop: ramp(t, 1.2, 5), ring: ramp(t, 6.2, 1.2), dist: 4.4, yaw: 0.75 + drift(t, 0.03), pitch: 0.12, px: 0.25 }),
        timing: { drop: [0, 0], ring: [0, 0], sweep: [0, 0.2] },
        tags: (t) => [{ x: 0.05, y: 0.9, text: `<b>${left(t)}</b> spots left`, kind: 'tally light over', alpha: ramp(t, 0.4, 0.6) }],
        notes: `Spots disappear in the order of their score, the least convincing first. Amber rings are annotated nodules. The only input was the raw scan. The judge here is ${judgeInWords(json.joinedVal)}. That worked best on validation, out of four ways we had written down.`,
      },
    ],
  };
}

function examScene({ json }) {
  const { joinedTest: test, joinedVal: val, evalTest } = json;
  const at = test.headline;
  const missed = at.nodules.total - at.nodules.found;
  const gap = Math.abs(val.headline.nodules.recall - at.nodules.recall) * 100;
  const direction = at.nodules.recall >= val.headline.nodules.recall ? 'above' : 'below';
  const view = { dist: 7.9, ty: 2.35, fov: 40, py: 0.24 };
  return {
    id: 'exam', set: 'exam', name: 'The exam', enter: { kind: 'black', length: 1.8 },
    beats: [
      {
        title: 'The exam, from raw scan to answer.', caption: `The same ${test.scans} locked scans, but this time no list. Every film is one real nodule.`,
        at: 'bottom', move: 0.01, sound: 'hall', proof: ['exam'],
        pose: (t) => ({ ...view, fit: 1, result: 0, power: 1.2, idle: 0.045, yaw: 0.16 - drift(t, 0.006), dist: 8.1 - drift(t, 0.03) }),
        notes: 'We wrote the rules for this test before running it: which networks, how to combine the scores, where the line is, and what counts as found. All of it was chosen on validation scans. The program refuses to run the test a second time.',
      },
      {
        title: `${at.nodules.found} of ${at.nodules.total}`, caption: `With ${at.fp_per_scan.toFixed(1)} false alarms per scan, starting from nothing but the scan.`,
        at: 'bottom', size: 'big', move: 4.5, sound: 'lights', proof: ['exam', 'curve'],
        pose: (t) => ({ ...view, fit: 1, result: 1, yaw: 0.05 - drift(t, 0.006), dist: 7.4 }),
        timing: { result: [0.4, 4] },
        notes: `The scout had reached ${test.unet_only.nodules.found} of the ${test.unet_only.nodules.total}. The judge dropped ${test.unet_only.nodules.found - at.nodules.found} of those while removing ${Math.round((1 - at.false_alarms / test.unet_only.false_alarms) * 100)}% of the wrong spots. The line was set where validation gave ${val.headline.fp_per_scan.toFixed(1)} false alarms per scan. Here it gave ${at.fp_per_scan.toFixed(1)}, and we report it as it came. The share found is ${gap.toFixed(0)} points ${direction} validation. The first test was also above it, on the same ${test.scans} scans, so these scans may simply be a little easier. If someone compares this with the ${evalTest.at_chosen_threshold.nodules.found} from before: that was the judge alone, with a ready-made list and a stricter rule for what counts as a match, so it is not the same measurement.`,
      },
      {
        title: `${missed} are still dark.`, caption: 'A missed nodule matters more than a false alarm. This is what a next version has to fix.',
        at: 'bottom', move: 5, sound: 'off', proof: ['limits'],
        pose: (t) => ({ ...view, result: 1, power: 0.42, ring: 0.35, idle: 0.16, yaw: -0.10 - drift(t, 0.006), dist: 6.4 }),
        leave: { pose: { power: 0, ring: 0 } },
        notes: `${test.failure_case ? `The largest one it missed is ${test.failure_case.diameter_mm.toFixed(1)} mm wide.` : ''} Say plainly that a real hospital could not use this. Then name what we would do next: train on all scans, use the radiologists' own outlines instead of balls, and test on scans from somewhere else.`,
      },
    ],
  };
}

function endScenes({ json }, { sheetPoint }) {
  const ours = json.scan.nodule;
  const heroFound = json.joinedTest.protagonist_scan.nodules.some((n) => n.found && Math.abs(n.diameter_mm - ours.diameter_mm) < 1e-6);
  return [
    {
      id: 'limits', set: 'chest', name: 'What we do not claim', enter: { kind: 'cross', length: 2.4 },
      beats: [
        {
          title: 'This is not a diagnosis.', caption: 'One dataset. About a hundred test nodules. It marks spots. It does not measure them, and it cannot say what they are.',
          at: 'left', move: 6, sound: 'hall', proof: ['limits'],
          arrive: { dist: 5.6 },
          pose: (t) => ({ ...LUNGS, bones: 1, ambient: 0.5, key: 1.1, glow: 0.14, lamps: 0.5, dist: 5.7, yaw: -0.55 + drift(t, 0.03), pitch: 0.06, px: 0.36 }),
          notes: 'It is better to say this before someone asks. The data has no diagnosis, so the system cannot tell a harmless nodule from a dangerous one. It is a student research prototype.',
        },
      ],
    },
    {
      id: 'end', set: 'chest', name: 'Found',
      beats: [
        {
          title: heroFound ? 'Found.' : 'It missed ours.', caption: `${ours.diameter_mm.toFixed(1)} mm, among ${count(json.scan.voxels_total)} voxels.<br>Everything you saw was real data.`,
          at: 'left', size: 'huge', move: 6.5, wait: 4, sound: 'home', proof: [],
          pose: (t) => ({ film: 1, plate: 1, fly: 0, dist: 10.2 - drift(t, 0.02), fov: 32, px: 0.43, py: 0.02, yaw: -0.04 }),
          timing: { bones: [0, 1.6], vessels: [0, 1.8], haze: [0, 1.8], lamps: [0, 1.4], glow: [0, 2], plate: [0.8, 1], fly: [1.2, 4.4], film: [3, 2.4] },
          tags: (t) => [{ world: sheetPoint, text: '', kind: `ring tiny${heroFound ? '' : ' dashed'}`, alpha: ramp(t, 7, 0.8) }],
          notes: 'Leave this on screen for questions. Press G to jump to any scene, and D inside a scene for its details. Credits: LUNA16 (CC BY 4.0), LIDC-IDRI (CC BY 3.0). The pipeline follows ideas from Deep Learning with PyTorch by Stevens, Antiga and Viehmann.',
          credits: 'LUNA16 (CC BY 4.0), LIDC-IDRI (CC BY 3.0). Pipeline ideas from Stevens, Antiga and Viehmann, Deep Learning with PyTorch. Research prototype, not a diagnostic tool.',
        },
      ],
    },
  ];
}

export const scoutScenes = (assets, place) => [
  darkScene(), ballScene(assets, place), valleyScene(assets), sweepScene(assets), clearScene(assets), examScene(assets), ...endScenes(assets, place),
];
