import * as THREE from 'three';
import { createAtmosphere } from '../../presentation/shared/atmosphere.js';
import { waitForFonts } from '../../presentation/shared/fonts.js';
import { bindInput } from '../../presentation/shared/input.js';
import { createOverlay } from '../../presentation/shared/overlay.js';
import { createStage } from '../../presentation/shared/stage.js';
import { createTimeline } from '../../presentation/shared/timeline.js';
import { BEATS } from './beats/index.js';
import { DEFAULT_STATE } from './config/defaultState.js';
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

async function boot() {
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
    defaultState: DEFAULT_STATE,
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
}

boot();
