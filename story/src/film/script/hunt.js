import { drift, ramp } from '../blend.js';

const count = (n) => Math.round(n).toLocaleString('en-US').replace('-', '−');

/** Scene 1 and 2: from a sheet of films to the inside of the chest. */
export function huntScenes({ json }, { hero, sheetPoint }) {
  const { scan } = json;
  const { nodule } = scan;
  const width = `${nodule.diameter_mm.toFixed(1)} mm`;
  const at = { tx: hero.x, ty: hero.y, tz: hero.z };
  const spot = sheetPoint;
  const ribs = { vessels: 1, bones: 1, haze: 1, glow: 0.2, ambient: 0.6, key: 1.3 };
  return [
    {
      id: 'films', set: 'chest', name: 'Find the nodule',
      beats: [
        {
          title: 'Find the nodule.', caption: `One chest CT, printed as films. A nodule ${width} wide is on one of these 20.`,
          at: 'left', wait: 2.1, move: 0.01, sound: 'tube', proof: ['find'],
          pose: (t) => ({ film: 1, flicker: 1, plate: 1, dist: 9.0 - drift(t, 0.03), fov: 32, px: 0.33, py: 0.02, yaw: -0.05 + drift(t, 0.0022) }),
          notes: 'Say nothing for a few seconds and let people search. This is one real patient. A radiologist does this for hundreds of pictures per scan. Only one of these 20 films shows a nodule that the experts annotated.',
        },
        {
          title: 'Here.', caption: `It is on ${scan.nodule_ball_slices} of the scan's ${scan.shape_irc[0]} slices.`,
          at: 'left', move: 3.2, sound: 'pass', proof: ['find'],
          pose: (t) => ({ film: 1, plate: 1, alone: 1, dist: 1.32 - drift(t, 0.004), fov: 32, tx: spot.x, ty: spot.y, tz: 0, px: 0.66 }),
          timing: { flicker: [0, 0] }, // the tube is on by now; it stutters only once
          tags: (t) => [{ world: spot, text: '', kind: 'ring', alpha: ramp(t, 3, 0.6) }, { world: spot, text: width, kind: 'note', alpha: ramp(t, 3.5, 0.6) }],
          notes: 'Let them see how small and faint it is. It is easy to mistake for a vessel seen end-on. This nodule is our main character: the same one comes back in every chapter. We did not pick it by hand. A rule written before we saw any prediction chose it: from a fixed sample of scans, the nodule closest to the median size. Its scan belongs to the locked test set, so no network ever learned from it.',
        },
        {
          title: 'Stack them, and you get a person.', caption: '', at: 'left', move: 5.5, sound: 'lift', wait: 2.8,
          pose: (t) => ({ ...ribs, film: 0, fly: 1, plate: 0, dist: 6.6, yaw: 0.62 + drift(t, 0.02), pitch: 0.16, fov: 32, px: 0.24 }),
          timing: { alone: [0, 0.8], film: [0.4, 2.2], fly: [0, 4.2], plate: [4.3, 1.8], bones: [3.6, 2.2], vessels: [3.9, 2.0], haze: [3.9, 2.2], glow: [2.2, 2.5] },
          notes: 'The films lift off the box and settle at their true height in the body. Everything from here on is this one scan, drawn live from its measurements. Nothing is a stock model.',
        },
      ],
    },
    {
      id: 'chest', set: 'chest', name: '62 million voxels',
      beats: [
        {
          title: `${Math.floor(scan.voxels_total / 1e6)} million voxels.`, caption: 'Each one measures how much X-ray the body absorbed at that point.',
          at: 'left', move: 4, sound: 'pass', proof: ['plan'],
          pose: (t) => ({ ...ribs, dist: 5.7, yaw: 0.2 - drift(t, 0.035), pitch: 0.05, fov: 32, px: 0.25, fly: 1 }),
          notes: `The exact number is ${count(scan.voxels_total)}. We added the colour: the scanner only gives grey values. The shape and the light come from the data.`,
        },
        {
          title: `About ${scan.nodule_ball_voxels} are the nodule.`, caption: 'We built a system that finds them, starting from nothing but the scan.',
          at: 'left', move: 7, sound: 'dive', proof: ['plan'],
          pose: (t) => ({
            ...ribs, ...at, bones: 0, dist: 0.40 - drift(t, 0.001), yaw: -2.09 + drift(t, 0.012), pitch: 0.15, fov: 34, px: 0.24, aperture: 0.03, nodule: 1, lamp: 0.16, fly: 1,
          }),
          timing: { bones: [0.6, 3], nodule: [3, 2], lamp: [4.4, 2.6], aperture: [3.4, 3] },
          notes: 'We fly in to the same nodule. The amber tissue is the nodule itself, coloured by us. The branches are blood vessels: at this scale they look just like it on a single slice, and telling them apart is the whole problem. 233 is the number of voxels in a ball with the annotated diameter.',
        },
      ],
    },
  ];
}
