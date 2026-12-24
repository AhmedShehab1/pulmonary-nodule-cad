import * as THREE from 'three';
import { blend, clamp01 } from './blend.js';
import { createPasses } from './gl.js';
import { createPost } from './post.js';

export const GRADE = Object.freeze({
  bloom: 0.075, exposure: 1, contrast: 1.34, saturation: 1.26, vignette: 0.42, grain: 0.032, black: 0, warmth: 0,
});
const REST = 60; // seconds after which every scene has settled
const MIN_SCALE = 0.55;
const MAX_PIXELS = 3.1e6;

/** Lowers the resolution when frames stay slow, so weaker machines still move smoothly. */
function createQuality(onChange) {
  let scale = 1;
  let slow = 0;
  return {
    scale: () => scale,
    watch(ms) {
      slow = ms > 21 ? slow + 1 : Math.max(0, slow - 0.5);
      if (slow > 24 && scale > MIN_SCALE) {
        scale = Math.max(MIN_SCALE, scale * 0.86);
        slow = 0;
        onChange();
      }
    },
  };
}

/**
 * Plays a list of beats. Beats that share a set are one continuous camera move; between sets
 * two pictures are mixed. Any beat can be drawn at any time, which is also how stills are made.
 */
export function createDirector({ canvas, beats, makeSet, isReduced }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.autoClear = false;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setPixelRatio(1);
  const gpu = createPasses(renderer);
  const post = createPost(gpu);
  const sets = new Map();
  let size = { width: 4, height: 4 };
  let now = { index: -1, start: 0, from: null };
  let before = null;
  let live = null;

  function resize() {
    const ratio = Math.min(window.devicePixelRatio || 1, 2) * 0.82;
    const wanted = window.innerWidth * window.innerHeight * ratio * ratio;
    const fit = ratio * Math.min(1, Math.sqrt(MAX_PIXELS / wanted)) * quality.scale();
    size = { width: Math.round(window.innerWidth * fit), height: Math.round(window.innerHeight * fit) };
    renderer.setSize(size.width, size.height, false);
    post.resize(size.width, size.height);
    gpu.resizeSlots(size.width, size.height);
    sets.forEach((set) => set.resize(size.width, size.height));
  }
  const quality = createQuality(() => resize());

  function setFor(beat) {
    if (!sets.has(beat.set)) {
      const set = makeSet(beat.set, gpu);
      set.resize(size.width, size.height);
      sets.set(beat.set, set);
    }
    return sets.get(beat.set);
  }

  const target = (beat, t) => ({ ...setFor(beat).defaults, ...(typeof beat.pose === 'function' ? beat.pose(t) : beat.pose) });
  const gradeOf = (beat) => ({ ...GRADE, ...beat.grade });

  /** Where a beat begins when nothing was playing: its own arrival, or the settled beat before it. */
  function startOf(index, to) {
    const beat = beats[index];
    if (beat.arrive) {
      return { pose: { ...to.pose, ...beat.arrive }, grade: to.grade };
    }
    const previous = index > 0 ? beats[index - 1] : beat;
    return previous.set === beat.set && previous !== beat ? { pose: target(previous, REST), grade: gradeOf(previous) } : null;
  }

  /** Values of beat `index` after `t` seconds, coming from `from` (or from the settled beat before). */
  function valuesAt(index, t, from) {
    const beat = beats[index];
    const to = { pose: target(beat, t), grade: gradeOf(beat) };
    const start = isReduced() ? null : from || startOf(index, to);
    if (!start) {
      return to;
    }
    const length = beat.move || 2.4;
    return {
      pose: blend(start.pose, to.pose, t, { length, timing: beat.timing }),
      grade: blend(start.grade, to.grade, t, { length: Math.min(length, 2.4) }),
    };
  }

  function draw(slot, index, t, from) {
    const beat = beats[index];
    const values = valuesAt(index, t, from);
    const set = setFor(beat);
    const picture = set.render(renderer, values.pose, { beat: t, scene: performance.now() / 1000, reduced: isReduced(), slot });
    const color = post.applyLens(slot, picture, { focus: picture.focus, aperture: values.pose.aperture || 0 });
    return { color, values, set };
  }

  function show(index, t, from, leaving) {
    const beat = beats[index];
    const length = beat.enter?.length ?? 1.1;
    const mixing = leaving && !isReduced() && t < length;
    const old = mixing ? draw(1, leaving.index, leaving.age + t, leaving.from) : null;
    const fresh = draw(0, index, t, from);
    live = { ...fresh, index, t };
    post.present({
      color: fresh.color, other: old && old.color, mix: clamp01(t / length), kind: beat.enter?.kind === 'push' ? 1 : 0,
      grade: fresh.values.grade, time: performance.now() / 1000,
    });
  }

  function go(index) {
    const beat = beats[index];
    const same = live && now.index >= 0 && beats[now.index].set === beat.set;
    before = live && !same ? { index: now.index, age: (performance.now() - now.start) / 1000, from: now.from } : null;
    now = { index, start: performance.now(), from: same ? live.values : null };
  }

  let last = 0;
  function frame(stamp) {
    if (last) quality.watch(stamp - last);
    last = stamp;
    const t = isReduced() ? REST : (performance.now() - now.start) / 1000;
    show(now.index, t, now.from, before);
    return { t, project: live.set.project, pose: live.values.pose };
  }

  resize();
  window.addEventListener('resize', resize);
  return {
    go,
    frame,
    pause: () => { last = 0; },
    /** Draws a beat once, unseen, so its shaders and textures are ready when it is needed. */
    prepare(index) {
      const { color, values } = draw(0, index, REST, null);
      post.present({ color, grade: { ...values.grade, black: 1 }, time: 0 });
    },
    /** Draws one exact moment, for stills and tests. */
    still(index, t) {
      show(index, t, null, null);
      return { t, project: live.set.project, pose: live.values.pose };
    },
    stats: () => ({ ...size, scale: quality.scale() }),
  };
}
