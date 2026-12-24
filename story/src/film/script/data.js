import { drift, ramp } from '../blend.js';

const count = (n) => Math.round(n).toLocaleString('en-US').replace('-', '−');
const signed = (v, digits) => v.toFixed(digits).replace('-', '−');

const LUNGS = { vessels: 1, haze: 1, glow: 0.16, ambient: 0.55, key: 1.25, fly: 1 };

/** Scene 4: the nodule's slice as a landscape, and the clipping of its extremes. */
function landScene({ json }, { space }) {
  const { scan, film } = json;
  const base = space.sliceHeight(film.land.slice);
  const ground = { land: 1, rise: 1, day: 1, fly: 1, sunHeight: 13, fov: 38 };
  const daylight = { exposure: 0.95, contrast: 1.3, saturation: 1.25, vignette: 0.3, warmth: 0.1 };
  return {
    id: 'land', set: 'chest', name: 'One slice, as a landscape',
    beats: [
      {
        title: 'One slice, as a landscape.', caption: 'Height is density. The lungs are valleys, the ribs are peaks.',
        at: 'top', tone: 'dark', move: 7, wait: 3.2, sound: 'wind', proof: ['range'], grade: daylight,
        pose: (t) => ({ ...ground, dist: 2.5, yaw: 0.62 + drift(t, 0.016), pitch: 0.19, tx: 0.0, ty: base + 0.22, tz: 0.0, sunTurn: 52, py: -0.22 }),
        // The marks fade before they are put away, and the slice appears once the lungs in front of it are gone.
        timing: { vessels: [0, 1.6], haze: [0, 1.6], glow: [0, 1.6], spots: [0, 0.7], ring: [0, 0.7], drop: [0.8, 0], sweep: [0.8, 0], land: [1.3, 1.5], day: [2.5, 3.2], rise: [2.9, 3.8] },
        notes: 'This is the slice with our nodule. We took the density of every pixel and used it as height. Nothing is sculpted by hand. CT density is measured in Hounsfield units: air is about −1000 and water is 0. That is why the lungs, full of air, are deep valleys.',
      },
      {
        title: 'Some of it is not the patient.', caption: `The scanner fills the corners with ${count(scan.hu_min)}, and dense bone climbs past 1,000.`,
        at: 'top', tone: 'dark', move: 5, sound: 'pass', proof: ['range'], grade: daylight,
        pose: (t) => ({ ...ground, dist: 2.1, yaw: 2.36 + drift(t, 0.014), pitch: 0.16, tx: 1.05, ty: base - 0.04, tz: -1.05, sunTurn: 95, py: -0.30 }),
        notes: `The cliff is the edge of the scanner's round field of view. Outside it there is no measurement, so the file holds a filler value of ${count(scan.hu_min)}. If we fed that to a network, most of its number range would be spent on nothing.`,
      },
      {
        title: 'So we cut the extremes off.', caption: 'Below −1,000 and above 1,000, everything is levelled. The lungs keep every detail.',
        at: 'top', tone: 'dark', move: 5, sound: 'level', proof: ['range'], grade: daylight,
        pose: (t) => ({ ...ground, clip: 1, dist: 2.35, yaw: 2.75 + drift(t, 0.014), pitch: 0.24, tx: 0.45, ty: base + 0.06, tz: -0.5, sunTurn: 95, py: -0.24 }),
        timing: { clip: [1.6, 3] },
        notes: 'Watch the abyss fill up and the peaks turn into flat tables. In the code this is a single line in ct.py that clips to −1000 and 1000. Press D for the histogram of this scan.',
      },
    ],
  };
}

/** Scene 5: the candidate list as lights inside the chest. */
function suspectScene({ json }) {
  const { candidates, summaryBest } = json;
  const total = candidates.full_scan_counts;
  const parts = [summaryBest.data.train, summaryBest.data.val];
  const sum = (key) => parts.reduce((n, part) => n + part[key], 0);
  return {
    id: 'suspects', set: 'chest', name: `${total.total} suspects`,
    beats: [
      {
        title: `${total.total} suspects.`, caption: 'The dataset lists every spot worth checking. These are the ones in our patient.',
        at: 'left', move: 5, wait: 2.4, sound: 'lights', proof: ['match'],
        pose: (t) => ({ ...LUNGS, suspects: 1, dist: 5.0, yaw: 0.35 + drift(t, 0.03), pitch: 0.1, fov: 32, px: 0.26 }),
        // The land sinks and goes dark first; its cut-off peaks return only when nobody can see them.
        timing: { rise: [0, 2.2], day: [0, 2.4], land: [1.8, 1.2], clip: [3.1, 0], vessels: [2.9, 2.2], haze: [2.9, 2.2], glow: [2.9, 2], suspects: [3.6, 3.2] },
        notes: 'Each light is a real row of the file candidates_V2.csv for this scan, at its real position. The list was made by older detection programs. We use version 2 because it contains more of the true nodules than version 1.',
      },
      {
        title: `${total.positives} are nodules.`, caption: `Across our training and validation scans it is 1 in ${count(sum('candidate_count') / sum('positive_count'))}.`,
        at: 'left', move: 4, sound: 'warm', proof: ['match'],
        pose: (t) => ({ ...LUNGS, suspects: 1, turn: 1, lamps: 0.34, dist: 4.5, yaw: 0.62 + drift(t, 0.03), pitch: 0.08, fov: 32, px: 0.26 }),
        timing: { turn: [0.4, 1.8], lamps: [0.6, 2.2] },
        notes: `The other ${total.negatives} look similar enough that a program marked them. This imbalance shapes everything that follows: a network that always says no would be right almost every time. Press D to see how we match this list to the experts' own annotations, which use slightly different centres.`,
      },
    ],
  };
}

/** Scene 6: positioning lasers, like the ones on a real scanner, cross at the nodule. */
function laserScene({ json }, { hero }) {
  const { scan } = json;
  const [x, y, z] = scan.nodule.candidate_xyz_mm;
  const [index, row, col] = scan.nodule.center_irc;
  const cross = { sheetX: hero.x, sheetY: hero.y, sheetZ: hero.z, sheetXOn: 0.6, sheetYOn: 0.6, sheetZOn: 0.6 };
  const near = { ...LUNGS, rest: 0.62, tx: hero.x, ty: hero.y, tz: hero.z, fov: 32, px: 0.28, lamp: 0.16, nodule: 1 };
  // One label on the edge of each laser sheet: left-right, front-back, head-foot.
  const edges = [[hero.x, 1.62, hero.z], [1.95, 1.0, hero.z], [1.5, hero.y, 1.35]].map((p) => hero.clone().set(...p));
  const labels = (texts, start) => (t) => texts.map((text, i) => ({ world: edges[i], text, kind: 'cyan big', alpha: ramp(t, start[i], 0.7) }));
  return {
    id: 'lasers', set: 'chest', name: 'An address in the body',
    beats: [
      {
        title: 'An address in millimetres.', caption: 'This is how the files say where a nodule is: three distances inside the patient.',
        at: 'left', move: 4.5, sound: 'laser', proof: ['address', 'match'],
        pose: (t) => ({ ...near, ...cross, dist: 5.2, yaw: 0.62 + drift(t, 0.02), pitch: 0.26, ty: hero.y + 0.1 }),
        timing: { suspects: [0, 1.4], turn: [0, 0.1], lamps: [0, 1.6], sheetXOn: [1.2, 1.2], sheetZOn: [2.2, 1.2], sheetYOn: [3.2, 1.2], sheetX: [0, 0], sheetY: [0, 0], sheetZ: [0, 0], lamp: [3.6, 1.4], nodule: [3, 1] },
        tags: labels([`x&ensp;${signed(x, 1)} mm`, `y&ensp;${signed(y, 1)} mm`, `z&ensp;${signed(z, 1)} mm`], [1.8, 2.8, 3.8]),
        notes: 'Real scanners use laser lines like these to position the patient. Each sheet lights up the real slice it passes through. The three numbers are millimetres from the scanner\'s reference point.',
      },
      {
        title: 'An address in the array.', caption: 'Subtract the scan\'s corner, divide by the voxel size, and reverse the order.',
        at: 'left', move: 4, sound: 'tick', proof: ['address'],
        pose: (t) => ({ ...near, ...cross, dist: 4.6, yaw: 0.82 + drift(t, 0.02), pitch: 0.34, ty: hero.y + 0.15 }),
        tags: labels([`column&ensp;${col}`, `row&ensp;${row}`, `slice&ensp;${index}`], [0.7, 1.2, 1.7]),
        notes: 'The computer needs whole numbers: slice, row, column. The trap is the order. Positions come as x, y, z, but the array is stored as z, y, x. Get it wrong and nothing crashes: you silently cut out the wrong part of the body. Press D for the arithmetic with these numbers.',
      },
    ],
  };
}

/** Which of the 32 pictures is in front: once through all of them, then back to the nodule. */
const leafAt = (t) => 2 + 28 * ramp(t, 2.5, 8) - 13 * ramp(t, 11, 3);

/** Scene 7: the classifier's input, lifted out of the lung and opened slice by slice. */
function boxScene({ json }, { hero }) {
  const { scan } = json;
  const share = ((100 * scan.crop_voxels) / scan.voxels_total).toFixed(2);
  const near = { ...LUNGS, tx: hero.x, ty: hero.y, tz: hero.z, fov: 32, px: 0.2 };
  return {
    id: 'box', set: 'chest', name: 'Cut out one small box',
    beats: [
      {
        title: 'Cut out one small box.', caption: `32 × 48 × 48 voxels around the suspect. That is ${share}% of the scan.`,
        at: 'left', move: 5, sound: 'lift', proof: ['box'],
        pose: (t) => ({ ...near, vessels: 1, cube: 1, cubeFill: 1, hole: 1, lift: 1, spin: 0.5 + drift(t, 0.10), dist: 1.62, yaw: 0.8 + drift(t, 0.01), pitch: 0.18, px: 0.34, rest: 0.30, nodule: 1, lamp: 0.05, aperture: 0.05, focus: 1.2 }),
        timing: { sheetXOn: [0.4, 1.4], sheetYOn: [0.4, 1.4], sheetZOn: [0.4, 1.4], cube: [0.8, 1.2], cubeFill: [2.2, 0.4], hole: [2.4, 0.2], lift: [2.5, 3.2], rest: [2.3, 2.6], spin: [2.5, 3.4], focus: [2.5, 3] },
        notes: 'The box is centred on the suspect. In the body it is 40 mm tall and 34 mm wide. We cut one like it for every suspect in the list, nodule or not.',
      },
      {
        title: 'This is all the judge sees.', caption: '32 small pictures, in order. A nodule comes and goes. A vessel keeps going.',
        at: 'left', shade: true, move: 3, sound: 'leaf', proof: ['box'],
        pose: (t) => ({ ...near, vessels: 0, haze: 0, glow: 0.12, lift: 1, leaves: 1, leaf: leafAt(t), dist: 1.62, yaw: 0.8, pitch: 0.18, px: 0.30, rest: 0.3, spin: 1.2 }),
        leave: { pose: { dist: 0.95, leaf: 17 } },
        timing: { cube: [0, 1.2], cubeFill: [0, 1.4], hole: [1.5, 0.1], leaves: [0.7, 1.8], leaf: [0, 0.01], vessels: [0, 1.4], haze: [0, 1.4], nodule: [0, 1], lamp: [0, 1] },
        tags: (t) => [{ world: 'cube', text: '', kind: 'ring small', alpha: Math.abs(leafAt(t) - 17) < 2.4 ? ramp(t, 4, 0.5) : 0 }],
        notes: 'Leaf through with the audience. The nodule appears around the middle pictures and disappears again. Vessels move sideways from picture to picture and stay visible. That is why our judge is a 3D network and not one that looks at a single picture.',
      },
    ],
  };
}

export const dataScenes = (assets, place) => [
  landScene(assets, place), suspectScene(assets), laserScene(assets, place), boxScene(assets, place),
];
