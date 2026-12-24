import { activateStaticFallback, tryCreateStage } from '../../presentation/shared/fallback.js';
import { waitForFonts } from '../../presentation/shared/fonts.js';
import { bindInput } from '../../presentation/shared/input.js';
import { createMotionPreference } from '../../presentation/shared/motion.js';
import { createOverlay } from '../../presentation/shared/overlay.js';
import { createTimeline } from '../../presentation/shared/timeline.js';
import { parseInitialBeatIndex } from '../../presentation/shared/url.js';
import { loadAssets } from './assets.js';
import { createBeats, STAGES } from './beats/index.js';
import { createDiagram, LOGICAL } from './engine/diagram.js';
import { createVolumeView } from './engine/volume.js';

const SETTLED_SECONDS = 90; // reduced motion shows every scene in its final state
const CROSSFADE_SECONDS = 0.45;
const PORTRAIT_RATIO = 1.1;

export const DEFAULT_VOLUME = Object.freeze({
  yaw: 0.35, pitch: 0.1, distance: 3.5, tx: 0, ty: 0.02, tz: 0,
  vessels: 1, haze: 1, bones: 0, slice: 0.6, sliceAlpha: 0, cut: 0, focus: 0, fade: 0,
});

/** Where the 1000 x 900 picture sits: right of the text, or above it on a narrow screen. */
function layoutRegion(width, height) {
  const portrait = width / height < PORTRAIT_RATIO;
  const box = portrait
    ? { x: 0.04 * width, y: 0.03 * height, w: 0.92 * width, h: 0.55 * height }
    : { x: 0.36 * width, y: 0.05 * height, w: 0.61 * width, h: 0.9 * height };
  const scale = Math.min(box.w / LOGICAL.width, box.h / LOGICAL.height);
  document.body.classList.toggle('portrait', portrait);
  return {
    x: box.x + (box.w - LOGICAL.width * scale) / 2,
    y: box.y + (box.h - LOGICAL.height * scale) / 2,
    scale,
  };
}

function createTrack(beats) {
  const root = document.getElementById('track');
  root.innerHTML = STAGES.map((name) => `<span>${name}</span>`).join('');
  return (beatIndex) => {
    const active = STAGES.indexOf(beats[beatIndex].stage);
    [...root.children].forEach((item, i) => {
      item.className = i === active ? 'now' : i < active ? 'done' : '';
    });
  };
}

function createPlayer({ volume, diagram, beats, motion }) {
  let current = null;
  let previous = null;
  let region = null;

  function resize() {
    const { innerWidth: width, innerHeight: height } = window;
    region = layoutRegion(width, height);
    volume.resize(width, height);
    diagram.resize(width, height, region);
  }

  function enter(beat) {
    previous = current;
    current = { beat, start: performance.now(), scroll: 0 };
  }

  const age = (scene, now) => (motion.isReduced() ? SETTLED_SECONDS : (now - scene.start) / 1000);

  /** Voxel coordinate to diagram coordinates, for marks that sit on the 3D volume. */
  function projectVoxel(irc) {
    const p = volume.project(irc);
    const [x, y] = diagram.toLogical(p.x, p.y);
    return { x, y, depth: p.depth, perMm: p.pxPerMm / region.scale };
  }

  function drawScene(scene, now, alpha) {
    const visible = scene && scene.beat.draw && alpha > 0;
    if (!visible) {
      return;
    }
    diagram.begin(alpha);
    scene.beat.draw(diagram, age(scene, now), { project: projectVoxel, scroll: scene.scroll });
  }

  function render(now, state) {
    const seconds = age(current, now);
    const drift = motion.isReduced() ? 0 : seconds * (current.beat.spin || 0);
    const animated = current.beat.animate ? current.beat.animate(seconds) : {};
    const center = { cx: region.x + 500 * region.scale, cy: region.y + 450 * region.scale };
    volume.render({ ...state, ...animated, yaw: state.yaw + drift }, { ...center, focal: 1500 * region.scale });

    const p = motion.isReduced() ? 1 : Math.min(1, (now - current.start) / 1000 / CROSSFADE_SECONDS);
    diagram.clear();
    drawScene(previous, now, 1 - p);
    drawScene(current, now, p);
  }

  function scroll(step) {
    current.scroll += step;
  }

  window.addEventListener('resize', resize);
  resize();
  return { enter, render, scroll, beats };
}

function bindScroll(player) {
  window.addEventListener('keydown', (event) => {
    const step = { ArrowUp: 1, ArrowDown: -1 }[event.key];
    if (step) {
      event.preventDefault();
      player.scroll(step);
    }
  });
  window.addEventListener('wheel', (event) => player.scroll(-Math.sign(event.deltaY)), { passive: true });
}

function bindSwipe(timeline) {
  let startX = null;
  window.addEventListener('touchstart', (event) => { startX = event.touches[0].clientX; }, { passive: true });
  window.addEventListener('touchend', (event) => {
    const dx = event.changedTouches[0].clientX - startX;
    if (Math.abs(dx) > 50) {
      (dx < 0 ? timeline.nextBeat : timeline.previousBeat)();
    }
  }, { passive: true });
}

function startLive({ player, beats, overlay, motion, firstBeat, onToggleMotion }) {
  const setTrack = createTrack(beats);
  const timeline = createTimeline({
    beats: beats.map((beat) => ({ ...beat, camera: [0, 0, 0], state: beat.volume || {} })),
    defaultState: DEFAULT_VOLUME,
    isReducedMotion: motion.isReduced,
    onBeatChange: (_beat, index, isStillCurrent) => {
      player.enter(beats[index]);
      setTrack(index);
      overlay.showBeat(beats[index], index, isStillCurrent);
    },
  });
  bindInput({
    onNext: timeline.nextBeat,
    onPrevious: timeline.previousBeat,
    onToggleNotes: overlay.toggleNotes,
    onToggleGrid: overlay.toggleGrid,
    onToggleHelp: overlay.toggleHelp,
    onToggleMotion,
    onCloseOverlays: overlay.closeOverlays,
  });
  bindScroll(player);
  bindSwipe(timeline);
  timeline.goToBeat(firstBeat);

  const frame = (now) => {
    player.render(now, timeline.advance(now));
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  return timeline;
}

async function boot() {
  const [assets] = await Promise.all([loadAssets(), waitForFonts()]);
  const beats = createBeats(assets);
  const firstBeat = parseInitialBeatIndex(window.location.search, beats.length);
  const motion = createMotionPreference();
  let navigation = null;
  const overlay = createOverlay({
    beats,
    isReducedMotion: motion.isReduced,
    onSelectBeat: (index) => navigation && navigation.goToBeat(index),
  });
  overlay.scheduleToastFade();
  const onToggleMotion = () => overlay.showToastMessage(motion.toggle() ? 'Reduced motion on' : 'Reduced motion off');

  const volume = tryCreateStage(document.getElementById('stage'), (canvas) =>
    createVolumeView(canvas, assets.images, assets.json.scan),
  );
  if (!volume) {
    navigation = activateStaticFallback({
      beats, initialBeatIndex: firstBeat, overlay, onToggleMotion, bindInputFn: bindInput,
    });
    return;
  }
  const diagram = createDiagram(document.getElementById('diagram'));
  const player = createPlayer({ volume, diagram, beats, motion });
  navigation = startLive({ player, beats, overlay, motion, firstBeat, onToggleMotion });
  document.body.dataset.ready = 'true';
}

boot().catch((error) => {
  document.getElementById('h').textContent = 'The story could not load';
  document.getElementById('s').textContent = `${error.message}. Serve the repository root over http, or open the built file.`;
  document.getElementById('txt').style.opacity = 1;
});
