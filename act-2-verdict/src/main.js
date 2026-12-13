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
import { loadAct2Assets } from './assets.js';
import { buildBeats } from './beats/index.js';
import { DEFAULT_STATE } from './config/defaultState.js';
import { createAugmentGhosts } from './scene/augmentGhosts.js';
import { createBalanceStream } from './scene/balanceStream.js';
import { createCandidateTrap } from './scene/candidateTrap.js';
import { createCropCube } from './scene/cropCube.js';
import { createFrocChart } from './scene/frocChart.js';
import { createPilotFlip } from './scene/pilotFlip.js';
import { createPortals } from './scene/portals.js';
import { createScoreMeter } from './scene/scoreMeter.js';

function createAct2Scenes(scene, loaded) {
  const atmosphere = createAtmosphere();
  const portals = createPortals();
  const { metrics, textures } = loaded;
  const cropCube = createCropCube(textures);
  const candidateTrap = createCandidateTrap({ trapMetrics: metrics.trap });
  const balanceStream = createBalanceStream({ balanceMetrics: metrics.balance });
  const augmentGhosts = createAugmentGhosts({
    protagonistSlices: textures.protagonistSlices,
    augMetrics: metrics.aug,
  });
  const pilotFlip = createPilotFlip({ pilot: metrics.pilot, augMetrics: metrics.aug });
  const frocChart = createFrocChart({ costMetrics: metrics.cost });
  const scoreMeter = createScoreMeter({ verdictMetrics: metrics.verdict });

  scene.add(
    atmosphere.group,
    cropCube.group,
    candidateTrap.group,
    balanceStream.group,
    augmentGhosts.group,
    pilotFlip.group,
    frocChart.group,
    scoreMeter.group,
    portals.group,
  );

  return {
    cropCube,
    downstreamScenes: [
      atmosphere,
      candidateTrap,
      balanceStream,
      augmentGhosts,
      pilotFlip,
      frocChart,
      scoreMeter,
      portals,
    ],
  };
}

/**
 * `?debug` exposes the stage (scene + camera) so layout tests can project 3D
 * labels to screen space. Off by default; nothing else reads it.
 */
function exposeDebugStage(stage) {
  if (new URLSearchParams(window.location.search).has('debug')) {
    window.__ACT2_STAGE__ = stage;
  }
}

function startWebGLPresentation({
  stage,
  beats,
  loaded,
  overlay,
  motion,
  initialBeatIndex,
  onToggleMotion,
}) {
  const { cropCube, downstreamScenes } = createAct2Scenes(stage.scene, loaded);
  const frame = {
    seconds: 0,
    reducedMotion: motion.isReduced(),
    noduleWorldPosition: new THREE.Vector3(),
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
    if (cropCube) {
      cropCube.update(state, frame);
    }
    stage.updateNoduleLight(frame.noduleWorldPosition, state.noduleGlow);
    stage.bloomPass.strength = state.bloom;
    downstreamScenes.forEach((sceneModule) => sceneModule.update(state, frame));

    stage.updateCamera(state, frame.seconds, frame.reducedMotion);
    stage.render();
  }

  timeline.goToBeat(initialBeatIndex);
  requestAnimationFrame(render);
  exposeDebugStage(stage);
  return timeline;
}

async function boot() {
  const [, loaded] = await Promise.all([waitForFonts(), loadAct2Assets()]);
  const activeBeats = buildBeats(loaded.metrics, loaded.textures);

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
    loaded,
    overlay,
    motion,
    initialBeatIndex,
    onToggleMotion,
  });
}

boot();
