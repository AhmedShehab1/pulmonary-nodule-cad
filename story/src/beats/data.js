import { AMBER, CYAN, GREY, INK, count, mix, ramp } from '../engine/diagram.js';

const STAGE = 'The data';

function drawHistogram(d, scan, box, reveal) {
  const { edges, counts } = scan.histogram;
  const peak = Math.log10(Math.max(...counts));
  const x = (hu) => box.x + ((hu - edges[0]) / (edges[edges.length - 1] - edges[0])) * box.w;
  counts.forEach((n, i) => {
    const h = n > 0 ? (Math.log10(n) / peak) * box.h * reveal : 0;
    const kept = edges[i] >= -1000 && edges[i] < 1000;
    d.rect([x(edges[i]), box.y + box.h - h, box.w / counts.length - 1.2, h], { fill: kept ? '#c9ced0' : '#4a5157' });
  });
  d.line([[box.x, box.y + box.h], [box.x + box.w, box.y + box.h]], { color: '#59616780', width: 1 });
  return x;
}

function clipBeat({ json, images }) {
  const { scan } = json;
  const box = { x: 60, y: 560, w: 880, h: 220 };
  const share = ((100 * scan.voxels_below_minus_1000) / scan.voxels_total).toFixed(0);
  return {
    stage: STAGE,
    shortTitle: 'Keep the range that matters',
    headline: 'Keep the range that matters',
    subtitle: `CT values are Hounsfield units: air is −1000, water is 0. This file runs from ${count(scan.hu_min)} to ${count(scan.hu_max)}. We clip it to −1000…1000, so scanner padding and dense bone stop stretching the scale.`,
    metric: `${share}% of this scan's voxels lie below −1000: empty space outside the patient and noise in air.`,
    notes: 'Left: the raw values stretched over the full range, so the lung is flat grey. Right: the same slice after clipping, where vessels stand out. The bars are this scan\'s real histogram on a log scale. In code this is one line in ct.py: ct_a.clip(-1000, 1000, ct_a). The numbers on this screen come from scan.json, exported from the scan itself.',
    draw(d, t) {
      const [w, h] = [images.huRaw.width, images.huRaw.height];
      [['huRaw', 60, 'Raw values'], ['huClipped', 520, 'After clipping']].forEach(([key, x, label], i) => {
        d.fade(ramp(t, 0.2 + i * 2.4), () => {
          d.image(images[key], [0, h * 0.16, w, h * 0.72], [x, 20, 420, 420 * 0.72]);
          d.text(label, x, 360, { size: 24, weight: 500 });
        });
      });
      const x = drawHistogram(d, scan, box, ramp(t, 0.8, 1.2));
      d.fade(ramp(t, 2.2), () => {
        [-1000, 1000].forEach((hu) => {
          d.line([[x(hu), box.y - 36], [x(hu), box.y + box.h]], { color: CYAN, width: 2 });
          d.text(hu < 0 ? '−1000' : '1000', x(hu), box.y - 48, { size: 22, align: 'center' });
        });
        d.text('kept', x(0), box.y - 14, { size: 22, align: 'center' });
      });
      d.text(count(scan.hu_min), box.x, box.y + box.h + 34, { size: 20, color: GREY });
      d.text(count(scan.hu_max), box.x + box.w, box.y + box.h + 34, { size: 20, color: GREY, align: 'right' });
      d.text('Hounsfield units, number of voxels on a log scale', box.x + box.w / 2, box.y + box.h + 34, { size: 20, color: GREY, align: 'center' });
    },
  };
}

/** Patient millimetres to voxel `[index, row, col]`, kept fractional. */
function toVoxel([x, y, z], scan) {
  const [ox, oy, oz] = scan.origin_xyz_mm;
  const [sx, sy, sz] = scan.spacing_xyz_mm;
  return [(z - oz) / sz, (y - oy) / sy, (x - ox) / sx];
}

function suspectsBeat({ json }) {
  const { scan, candidates, summaryBest } = json;
  const spots = candidates.candidates.map(([x, y, z, positive]) => ({ irc: toVoxel([x, y, z], scan), positive }));
  const total = candidates.full_scan_counts;
  const split = [summaryBest.data.train, summaryBest.data.val];
  const all = split.reduce((sum, part) => sum + part.candidate_count, 0);
  const real = split.reduce((sum, part) => sum + part.positive_count, 0);
  return {
    stage: STAGE,
    shortTitle: 'A list of suspects',
    headline: `${total.total} suspects, ${total.positives}&nbsp;nodules`,
    subtitle: `LUNA16 comes with a list of spots worth checking. In this patient it holds ${total.total}: <b>${total.positives} are nodules</b>, and the other ${total.negatives} are not.`,
    metric: `Across the scans we trained and validated on: ${count(all)} spots, ${count(real)} real. That is 1 in ${count(all / real)}.`,
    notes: 'Every dot is a real row of candidates_V2.csv for this scan, placed at its real position in the lung. Rings mark the rows labelled 1. We use version 2 of the list because it contains more of the annotated nodules than version 1. This extreme imbalance drives everything that happens in the next chapter.',
    volume: { fade: 1, yaw: -0.25, pitch: 0.12, distance: 3.2, vessels: 0.35, haze: 1 },
    spin: 0.05,
    draw(d, t, { project }) {
      spots.forEach((spot, i) => {
        const p = project(spot.irc);
        d.fade(ramp(t, 0.6 + (i % 97) * 0.02, 0.4), () => {
          if (spot.positive) {
            d.fade(ramp(t, 3.4), () => d.ring(p.x, p.y, 13, { width: 3 }));
          }
          d.dot(p.x, p.y, spot.positive ? 4 : 3, spot.positive && t > 3.4 ? AMBER : '#b9c4ca');
        });
      });
    },
  };
}

function matchBeat({ json, images }) {
  const { scan } = json;
  const { nodule, crop } = scan;
  const delta = nodule.candidate_xyz_mm.map((v, i) => Math.abs(v - nodule.annotation_xyz_mm[i]));
  const limit = nodule.diameter_mm / 4;
  const pxPerMm = 13.2;
  const side = 48 * scan.spacing_xyz_mm[0] * pxPerMm;
  const at = { x: 60, y: 30 };
  // The crop is cut around the candidate's voxel, which sits at column 24, row 24 of the tile.
  const candidate = toVoxel(nodule.candidate_xyz_mm, scan);
  const place = (xyz) => {
    const [, row, col] = toVoxel(xyz, scan);
    const mm = scan.spacing_xyz_mm[0] * pxPerMm;
    return [
      at.x + (24.5 + col - Math.floor(candidate[2])) * mm,
      at.y + (24.5 + row - Math.floor(candidate[1])) * mm,
    ];
  };
  return {
    stage: STAGE,
    shortTitle: 'Same spot, two addresses',
    headline: 'Same spot, two&nbsp;addresses',
    subtitle: 'The suspect list has positions but no sizes. The doctors\' answer key has sizes, but its centres are slightly different. We call them the same nodule when they differ by at most <b>a quarter of the diameter</b> on every axis.',
    metric: `Here the limit is ${nodule.diameter_mm.toFixed(2)} ÷ 4 = ${limit.toFixed(2)} mm. All three axes pass.`,
    notes: 'This join is what gives each positive candidate a diameter. The picture is the real nodule. The ring is the annotated diameter, the amber dot is the doctors\' centre, the cyan dot is the centre in the candidate list. The rule is a box test per axis, in _match_annotation_diameter in datasets.py.',
    draw(d, t) {
      d.tile({ image: images.crop, columns: crop.columns, size: 48 }, 16, [at.x, at.y, side]);
      const [ax, ay] = place(nodule.annotation_xyz_mm);
      const [cx, cy] = place(nodule.candidate_xyz_mm);
      d.fade(ramp(t, 0.6), () => {
        d.ring(ax, ay, (nodule.diameter_mm / 2) * pxPerMm, { width: 3 });
        d.dot(ax, ay, 6, AMBER);
      });
      d.fade(ramp(t, 1.8), () => d.rect([ax - limit * pxPerMm, ay - limit * pxPerMm, 2 * limit * pxPerMm, 2 * limit * pxPerMm], { color: INK, width: 2, dash: [6, 5] }));
      d.fade(ramp(t, 2.8), () => d.dot(cx, cy, 6, CYAN));
      const legend = [[AMBER, 'Doctors\' centre and diameter', 0.6], [INK, 'Allowed difference', 1.8], [CYAN, 'Centre in the suspect list', 2.8]];
      legend.forEach(([color, label, start], i) => {
        d.fade(ramp(t, start), () => {
          d.dot(546, 60 + i * 44, 7, color);
          d.text(label, 566, 68 + i * 44, { size: 23 });
        });
      });
      ['left to right', 'front to back', 'head to foot'].forEach((axis, i) => {
        const y = 590 + i * 88;
        const scale = 380 / limit;
        d.fade(ramp(t, 3.6 + i * 0.5), () => {
          d.text(axis, 60, y + 8, { size: 24, color: GREY });
          d.rect([270, y - 14, limit * scale, 28], { fill: '#1d2124' });
          d.rect([270, y - 14, delta[i] * scale, 28], { fill: CYAN });
          d.text(`${delta[i].toFixed(2)} mm`, 270 + limit * scale + 22, y + 9, { size: 26, weight: 500 });
        });
      });
      d.fade(ramp(t, 3.6), () => d.text(`limit ${limit.toFixed(2)} mm`, 650, 556, { size: 20, color: GREY, align: 'right' }));
    },
  };
}

function coordinateRows(scan) {
  const mm = scan.nodule.candidate_xyz_mm;
  const shifted = mm.map((v, i) => v - scan.origin_xyz_mm[i]);
  const voxels = shifted.map((v, i) => v / scan.spacing_xyz_mm[i]);
  const show = (values, digits) => values.map((v) => v.toFixed(digits).replace('-', '−'));
  return [
    { label: 'Position in the patient, mm', values: show(mm, 1) },
    { label: `Subtract the scan's corner (${show(scan.origin_xyz_mm, 1).join(', ')})`, values: show(shifted, 1) },
    { label: `Divide by the voxel size (${show(scan.spacing_xyz_mm, 2).join(', ')} mm)`, values: show(voxels, 1) },
  ];
}

function coordinatesBeat({ json, images }) {
  const { scan } = json;
  const rows = coordinateRows(scan);
  const [index, row, col] = scan.nodule.center_irc;
  const side = 470;
  const at = { x: 500, y: 0 };
  const k = side / scan.shape_irc[1];
  const target = [at.x + col * k, at.y + row * k];
  return {
    stage: STAGE,
    shortTitle: 'From millimetres to an array index',
    headline: 'From millimetres to an array index',
    subtitle: 'The files locate a nodule in millimetres inside the patient. The computer needs a slice, a row and a column. Two steps get us there, and one trap: <b>the order flips</b>.',
    metric: 'Voxels are not cubes. Here a voxel is 0.70 × 0.70 mm wide but 1.25 mm tall, so each axis needs its own division.',
    notes: 'These are the real numbers for our nodule. Positions come as x, y, z, but the array is stored as slice, row, column, which is z, y, x. Getting that order wrong does not crash anything: it silently cuts out the wrong part of the body. The code is xyz2irc in coordinates.py. For scans whose axes are rotated it also applies the direction matrix, which is the identity for this scan.',
    draw(d, t) {
      const tileIndex = scan.slices.indices.findIndex((i) => i >= index);
      d.tile({ image: images.slices, columns: scan.slices.columns, size: scan.slices.size }, tileIndex, [at.x, at.y, side]);
      const sweep = ramp(t, 6, 1.4);
      d.fade(sweep, () => {
        d.line([[target[0], at.y], [target[0], mix(at.y, target[1] - 16, sweep)]], { color: CYAN });
        d.line([[at.x, target[1]], [mix(at.x, target[0] - 16, sweep), target[1]]], { color: CYAN });
        d.fade(ramp(t, 7.4), () => d.ring(target[0], target[1], 16, { width: 3 }));
      });
      const columns = [560, 720, 880];
      ['x', 'y', 'z'].forEach((axis, i) => d.text(axis, columns[i], 526, { size: 22, color: GREY, align: 'right' }));
      rows.forEach((item, i) => {
        const y = 570 + i * 62;
        d.fade(ramp(t, 0.4 + i * 1.4), () => {
          d.text(item.label, 0, y, { size: 19, color: i ? GREY : INK });
          item.values.forEach((value, j) => d.text(value, columns[j], y, { size: 28, align: 'right', weight: 500 }));
          d.line([[0, y + 20], [900, y + 20]], { color: '#1d2124', width: 1 });
        });
      });
      const settle = ramp(t, 4.6, 1.2);
      d.fade(ramp(t, 4.4), () => {
        [['column', col, 0, 2], ['row', row, 1, 1], ['slice', index, 2, 0]].forEach(([name, value, from, to]) => {
          const x = mix(columns[from], columns[to], settle);
          d.text(String(value), x, 804, { size: 40, align: 'right', weight: 600, color: CYAN });
          d.text(name, x, 836, { size: 20, align: 'right', color: GREY });
        });
        d.text('Keep the whole number, reverse the order', 0, 800, { size: 19, color: GREY });
      });
    },
  };
}

function cropCorners([index, row, col]) {
  const range = (center, size) => [center - size / 2, center + size / 2];
  const [is, rs, cs] = [range(index, 32), range(row, 48), range(col, 48)];
  return is.flatMap((i) => rs.flatMap((r) => cs.map((c) => [i, r, c])));
}

const BOX_EDGES = [[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6], [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

function cropBeat({ json, images }) {
  const { scan } = json;
  const corners = cropCorners(scan.nodule.center_irc);
  const share = ((100 * scan.crop_voxels) / scan.voxels_total).toFixed(2);
  const mm = [32 * scan.spacing_xyz_mm[2], 48 * scan.spacing_xyz_mm[1]];
  const OPEN = 4.2;
  return {
    stage: STAGE,
    shortTitle: 'Cut out one small box',
    headline: 'Cut out one small&nbsp;box',
    subtitle: `The judge never sees the whole scan. For each suspect we cut a box of 32 slices, 48 × 48 voxels each, with the suspect in the middle. That is ${count(scan.crop_voxels)} numbers: <b>${share}% of the scan</b>.`,
    metric: `In the body, the box is ${mm[0].toFixed(0)} mm tall and ${mm[1].toFixed(0)} mm wide.`,
    notes: 'First you see where the box sits in the patient. Then it opens into its 32 real slices, in order. The nodule fades in and out over the middle slices, while vessels continue through. That difference is what a 3D network can use and a single slice cannot show. In the code this is LunaDataset, tensor shape (1, 32, 48, 48).',
    volume: { fade: 1, yaw: 0.45, pitch: 0.1, distance: 2.5, vessels: 0.8 },
    delayed: [{ delayMs: 3600, durationMs: 700, state: { fade: 0 } }],
    draw(d, t, { project }) {
      d.fade(ramp(t, 0.8) * (1 - ramp(t, OPEN - 0.6, 0.6)), () => {
        const points = corners.map((corner) => project(corner));
        BOX_EDGES.forEach(([a, b]) => d.line([[points[a].x, points[a].y], [points[b].x, points[b].y]], { color: CYAN, width: 2 }));
        const p = project(scan.nodule.center_irc);
        d.ring(p.x, p.y, 9, { width: 2.5 });
      });
      for (let k = 0; k < 32; k++) {
        const x = 40 + (k % 8) * 117;
        const y = 90 + Math.floor(k / 8) * 160;
        d.fade(ramp(t, OPEN + k * 0.05, 0.5), () => {
          d.tile({ image: images.crop, columns: 8, size: 48 }, k, [x, y, 110]);
          const height = Math.abs(k - 16) * scan.spacing_xyz_mm[2];
          const radius = Math.sqrt(Math.max(0, (scan.nodule.diameter_mm / 2) ** 2 - height ** 2));
          d.fade(radius > 0 ? ramp(t, OPEN + 2.6) : 0, () => d.ring(x + 55, y + 55, (radius / scan.spacing_xyz_mm[0]) * (110 / 48) + 7, { width: 2.5 }));
          d.text(String(k + 1), x, y + 132, { size: 17, color: GREY });
        });
      }
    },
  };
}

function drawRaceLane(d, lane, done, elapsed) {
  const columns = 20;
  for (let i = 0; i < lane.total; i++) {
    const x = lane.x + (i % columns) * 21.5;
    const y = lane.y + Math.floor(i / columns) * 21.5;
    d.rect([x, y, 17, 17], { fill: i < done ? lane.color : '#1b1f22' });
  }
  d.text(lane.title, lane.x, lane.y - 74, { size: 27, weight: 500 });
  d.text(lane.detail, lane.x, lane.y - 42, { size: 20, color: GREY });
  d.text(`${done} of ${lane.total} boxes`, lane.x, lane.y + 268, { size: 26, weight: 500 });
  d.text(`after ${elapsed.toFixed(1)} s`, lane.x, lane.y + 300, { size: 21, color: GREY });
}

function cacheBeat({ json }) {
  const { cache } = json;
  const slow = cache.uncached_shuffled.ms_per_sample;
  const fast = cache.warm_shuffled_median.ms_per_sample;
  const total = cache.warm_shuffled_median.samples;
  const lanes = [
    { x: 30, y: 200, total, color: '#9aa2a7', ms: slow, title: 'Open the scan every time', detail: `${slow.toFixed(0)} ms per box` },
    { x: 540, y: 200, total, color: CYAN, ms: fast, title: 'Read the saved box', detail: `${fast.toFixed(1)} ms per box` },
  ];
  const full = (total * slow) / 1000;
  return {
    stage: STAGE,
    shortTitle: 'Open each scan once',
    headline: 'Open each scan once, not every&nbsp;time',
    subtitle: 'Cutting one small box means loading a whole scan from disk, and training asks for hundreds of thousands of boxes. So we cut each box once, compress it, and keep it. Every later pass reads only the box.',
    metric: `The race on the right runs at real speed. Saved boxes are ${count(cache.speedups.uncached_shuffled_vs_warm)} times faster.`,
    footnote: `Measured on Colab: ${total} boxes from ${cache.config.distinct_scans} scans`,
    notes: `Both sides replay our benchmark in real time, using the measured average for each. The left side would need ${full.toFixed(0)} seconds to finish. Reading in random order is what training does, so almost every box needs a different scan. Saved boxes are stored as 16-bit integers with gzip, ${cache.cache_disk.kib_per_candidate.toFixed(0)} KB each. An earlier version of this slide showed a larger speed-up; it was measured on an older uncompressed-float format we no longer use, so we measured again.`,
    draw(d, t) {
      const elapsed = Math.min(Math.max(t - 1.2, 0), full);
      lanes.forEach((lane) => {
        const done = Math.min(lane.total, Math.floor((elapsed * 1000) / lane.ms));
        const finish = (lane.total * lane.ms) / 1000;
        drawRaceLane(d, lane, done, Math.min(elapsed, finish));
      });
      d.fade(ramp(t, 2.4), () => {
        d.text('Time for one box, to scale', 30, 640, { size: 22, color: GREY });
        d.rect([30, 664, 920, 34], { fill: '#9aa2a7' });
        d.rect([30, 712, Math.max(3, (920 * fast) / slow), 34], { fill: CYAN });
        d.text(`${fast.toFixed(1)} ms`, 52, 738, { size: 22, weight: 500 });
        d.text(`${slow.toFixed(0)} ms`, 940, 690, { size: 22, weight: 600, color: '#000', align: 'right' });
      });
    },
  };
}

function splitGroups(json) {
  const { train, val } = json.summaryBest.data;
  const test = json.evalTest.data;
  const scans = json.scan.dataset_scans;
  const used = train.series_count + val.series_count + test.scans;
  return [
    { name: 'Train', count: train.series_count, color: '#87929a', note: 'the networks learn from these' },
    { name: 'Validation', count: val.series_count, color: CYAN, note: 'we compare versions and set thresholds on these' },
    { name: 'Test', count: test.scans, color: AMBER, note: 'locked away, opened once at the end' },
    { name: 'Not used', count: scans - used, color: '#24292d', note: 'subsets 6 to 8, left out to fit disk and time' },
  ];
}

function splitBeat({ json }) {
  const groups = splitGroups(json);
  const columns = 37;
  const step = 25;
  return {
    stage: STAGE,
    shortTitle: 'Split by scan, never by box',
    headline: 'Split by scan, never by&nbsp;box',
    subtitle: 'Boxes cut from the same scan look alike. If some land in training and others in the check, the score is flattering and wrong. So each scan goes, whole, to <b>one side only</b>.',
    notes: `Each square is one of the ${groups.reduce((sum, g) => sum + g.count, 0)} scans. Every tenth scan of subsets 0 to 5 is validation. Subset 9 is the test set, and the code refuses to load it during training: it raises an error called HeldOutLeakError. The split is by scan identifier. The LUNA16 files do not tell us whether two scans belong to the same person, so we say scan, not patient.`,
    draw(d, t) {
      let offset = 0;
      groups.forEach((group, g) => {
        for (let i = 0; i < group.count; i++) {
          const n = offset + i;
          const x = 36 + (n % columns) * step;
          const y = 20 + Math.floor(n / columns) * step;
          d.fade(ramp(t, 0.3 + g * 1.1 + (i / group.count) * 0.7, 0.3), () => d.rect([x, y, 20, 20], { fill: group.color }));
        }
        offset += group.count;
        d.fade(ramp(t, 0.6 + g * 1.1), () => {
          const y = 690 + g * 50;
          d.rect([36, y - 19, 22, 22], { fill: group.color });
          d.text(String(group.count), 130, y, { size: 28, weight: 600, align: 'right' });
          d.text(group.name, 150, y, { size: 26, weight: 500 });
          d.text(group.note, 300, y, { size: 22, color: GREY });
        });
      });
    },
  };
}

export const createDataBeats = (assets) => [
  clipBeat, suspectsBeat, matchBeat, coordinatesBeat, cropBeat, cacheBeat, splitBeat,
].map((create) => create(assets));
