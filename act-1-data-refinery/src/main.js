import * as THREE from 'three';
import { BEATS } from './beats/index.js';
import { createAtmosphere } from './engine/atmosphere.js';
import { bindInput } from './engine/input.js';
import { createOverlay } from './engine/overlay.js';
import { createStage } from './engine/stage.js';
import { createTimeline } from './engine/timeline.js';
import { createChestTextures } from './textures/chestCT.js';
import { createCrop } from './scene/crop.js';
import { createCsvStitch } from './scene/csvStitch.js';
import { createCtStack } from './scene/ctStack.js';
import { createHaystack } from './scene/haystack.js';
import { createHuSlice } from './scene/huSlice.js';
import { createLattice } from './scene/lattice.js';
import { createPortals } from './scene/portals.js';
import { createSpeedup } from './scene/speedup.js';
import { createSplitArc } from './scene/splitArc.js';

const FONT_LOAD_TIMEOUT_MS = 2000;

/**
 * Waits briefly for presentation webfonts before 2D canvas labels and CSV
 * plane textures are drawn, timing out so blocked font requests cannot stall
 * startup.
 *
 * @param {number} [timeoutMs=FONT_LOAD_TIMEOUT_MS]
 */
async function waitForFonts(timeoutMs = FONT_LOAD_TIMEOUT_MS) {
  if (!document.fonts) {
    return;
  }
  let timeoutId;
  const timeoutPromise = new Promise((resolve) => {
    timeoutId = setTimeout(resolve, timeoutMs);
  });
  const fontLoadPromise = Promise.all([
    document.fonts.load('500 30px "JetBrains Mono"'),
    document.fonts.load('italic 400 20px Newsreader'),
  ])
    .then(() => document.fonts.ready)
    .catch(() => undefined);

  try {
    await Promise.race([fontLoadPromise, timeoutPromise]);
  } catch {
    // Fallback fonts remain acceptable if webfont loading fails.
  } finally {
    clearTimeout(timeoutId);
  }
}

await waitForFonts();

const stage = createStage(document.getElementById('stage'));
const textures = createChestTextures();

const atmosphere = createAtmosphere();
const ctStack = createCtStack({ stackTexture: textures.stackTexture });
const haystack = createHaystack();
const csvStitch = createCsvStitch();
const huSlice = createHuSlice({
  rawTexture: textures.rawTexture,
  clampedTexture: textures.clampedTexture,
});
const lattice = createLattice();
const crop = createCrop({ cropTexture: textures.cropTexture });
const speedup = createSpeedup();
const splitArc = createSplitArc();
const portals = createPortals();

stage.scene.add(
  atmosphere.group,
  ctStack.group,
  haystack.group,
  csvStitch.group,
  huSlice.group,
  lattice.group,
  crop.group,
  speedup.group,
  splitArc.group,
  portals.group,
);

/**
 * Per-frame shared state populated by `ctStack.update()` before downstream
 * scene objects and the amber nodule key light read it.
 */
const frame = {
  seconds: 0,
  noduleWorldPosition: new THREE.Vector3(),
  stackRotation: new THREE.Euler(),
};

let timeline = null;

const overlay = createOverlay({
  beats: BEATS,
  onSelectBeat: (beatIndex) => timeline.goToBeat(beatIndex),
});

timeline = createTimeline({
  beats: BEATS,
  onBeatChange: (beat, beatIndex, isStillCurrent) => overlay.showBeat(beat, beatIndex, isStillCurrent),
});

bindInput({
  onNext: timeline.nextBeat,
  onPrevious: timeline.previousBeat,
  onToggleNotes: overlay.toggleNotes,
  onToggleGrid: overlay.toggleGrid,
  onToggleHelp: overlay.toggleHelp,
  onCloseOverlays: overlay.closeOverlays,
});
overlay.scheduleToastFade();

const downstreamScenes = [
  haystack,
  atmosphere,
  csvStitch,
  huSlice,
  lattice,
  crop,
  speedup,
  splitArc,
  portals,
];

function render(now) {
  requestAnimationFrame(render);
  frame.seconds = now / 1000;

  const state = timeline.advance(now);
  ctStack.update(state, frame);
  stage.updateNoduleLight(frame.noduleWorldPosition, state.nodule);
  downstreamScenes.forEach((sceneModule) => sceneModule.update(state, frame));

  stage.updateCamera(state, frame.seconds);
  stage.render();
}

timeline.goToBeat(0);
requestAnimationFrame(render);
