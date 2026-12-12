import * as THREE from 'three';
import { createAtmosphere } from '../../presentation/shared/atmosphere.js';
import { activateStaticFallback, tryCreateStage } from '../../presentation/shared/fallback.js';
import { waitForFonts } from '../../presentation/shared/fonts.js';
import { bindInput } from '../../presentation/shared/input.js';
import { createMotionPreference } from '../../presentation/shared/motion.js';
import { createOverlay } from '../../presentation/shared/overlay.js';
import { createStage } from '../../presentation/shared/stage.js';
import { createTimeline } from '../../presentation/shared/timeline.js';
import { parseInitialBeatIndex } from '../../presentation/shared/url.js';
import { createBeatsWithStoryAssets, loadAct1Assets } from './assets.js';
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

function resolveHuSliceProps(beat04, textures) {
  if (!beat04) {
    return {
      rawTexture: textures.rawTexture,
      clampedTexture: textures.clampedTexture,
      realNodule: null,
    };
  }
  return {
    rawTexture: beat04.rawTexture,
    clampedTexture: beat04.clampedTexture,
    realNodule: beat04.realNodule,
  };
}

function createActScenes(scene, storyAssets) {
  const { beat02 = null, beat04 = null, beat06 = null } = storyAssets || {};
  const textures = createChestTextures();
  const atmosphere = createAtmosphere();
  const ctStack = createCtStack({ stackTexture: textures.stackTexture });
  const haystack = createHaystack({ realCloud: beat02 });
  const csvStitch = createCsvStitch();
  const huSlice = createHuSlice(resolveHuSliceProps(beat04, textures));
  const lattice = createLattice();
  const crop = createCrop({
    cropTexture: textures.cropTexture,
    cropSliceTextures: beat06 ? beat06.sliceTextures : null,
  });
  const speedup = createSpeedup();
  const splitArc = createSplitArc();
  const portals = createPortals();

  scene.add(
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

  return {
    ctStack,
    downstreamScenes: [
      haystack,
      atmosphere,
      csvStitch,
      huSlice,
      lattice,
      crop,
      speedup,
      splitArc,
      portals,
    ],
  };
}

function startWebGLPresentation({
  stage,
  beats,
  storyAssets,
  overlay,
  motion,
  initialBeatIndex,
  onToggleMotion,
}) {
  const { ctStack, downstreamScenes } = createActScenes(stage.scene, storyAssets);

  /**
   * Per-frame shared state populated by `ctStack.update()` before downstream
   * scene objects and the amber nodule key light read it.
   */
  const frame = {
    seconds: 0,
    reducedMotion: motion.isReduced(),
    noduleWorldPosition: new THREE.Vector3(),
    stackRotation: new THREE.Euler(),
  };

  const timeline = createTimeline({
    beats,
    defaultState: DEFAULT_STATE,
    isReducedMotion: motion.isReduced,
    onBeatChange: (beat, beatIndex, isStillCurrent) => overlay.showBeat(beat, beatIndex, isStillCurrent),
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

  function render(now) {
    requestAnimationFrame(render);
    frame.seconds = now / 1000;
    frame.reducedMotion = motion.isReduced();

    const state = timeline.advance(now);
    ctStack.update(state, frame);
    stage.updateNoduleLight(frame.noduleWorldPosition, state.nodule);
    downstreamScenes.forEach((sceneModule) => sceneModule.update(state, frame));

    stage.updateCamera(state, frame.seconds, frame.reducedMotion);
    stage.render();
  }

  timeline.goToBeat(initialBeatIndex);
  requestAnimationFrame(render);
  return timeline;
}

async function boot() {
  const [, storyAssets] = await Promise.all([waitForFonts(), loadAct1Assets()]);
  const activeBeats = createBeatsWithStoryAssets(BEATS, storyAssets);

  const initialBeatIndex = parseInitialBeatIndex(window.location.search, activeBeats.length);
  const motion = createMotionPreference();
  let navigatorRef = null;

  const overlay = createOverlay({
    beats: activeBeats,
    isReducedMotion: motion.isReduced,
    onSelectBeat: (beatIndex) => navigatorRef && navigatorRef.goToBeat(beatIndex),
  });

  const onToggleMotion = () => {
    const enabled = motion.toggle();
    overlay.showToastMessage(enabled ? 'Reduced motion: on' : 'Reduced motion: off');
  };

  overlay.scheduleToastFade();

  const stage = tryCreateStage(document.getElementById('stage'), createStage);
  if (!stage) {
    navigatorRef = activateStaticFallback({
      beats: activeBeats,
      initialBeatIndex,
      fallbackBasePath: './fallback',
      overlay,
      onToggleMotion,
      bindInputFn: bindInput,
    });
    return;
  }

  navigatorRef = startWebGLPresentation({
    stage,
    beats: activeBeats,
    storyAssets,
    overlay,
    motion,
    initialBeatIndex,
    onToggleMotion,
  });
}

boot();
