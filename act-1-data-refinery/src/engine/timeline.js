import { DEFAULT_LOOK_AT, DEFAULT_TWEEN_DURATION_MS } from '../config/constants.js';
import { DEFAULT_STATE } from '../config/defaultState.js';
import { easeInOutCubic, lerp } from './math.js';

/**
 * Resolves a beat's partial state overrides and camera vectors into a complete
 * target state matching all keys of `DEFAULT_STATE`.
 */
export function createBeatTarget(beat) {
  const { state: overrides, camera: position, lookAt = DEFAULT_LOOK_AT } = beat;
  const target = { ...DEFAULT_STATE, ...overrides };
  [target.camX, target.camY, target.camZ] = position;
  [target.lookX, target.lookY, target.lookZ] = lookAt;
  return target;
}

/**
 * Owns beat navigation, cubic state tweening, and per-beat delayed transitions.
 */
export function createTimeline({ beats, onBeatChange }) {
  const state = { ...DEFAULT_STATE };
  let tweenFrom = { ...DEFAULT_STATE };
  let tweenTo = { ...DEFAULT_STATE };
  let tweenStart = 0;
  let tweenDuration = DEFAULT_TWEEN_DURATION_MS;
  let currentBeat = -1;
  let delayedTimers = [];

  function startTween(durationMs) {
    tweenFrom = { ...state };
    tweenStart = performance.now();
    tweenDuration = durationMs;
  }

  function clearDelayedTimers() {
    delayedTimers.forEach(clearTimeout);
    delayedTimers = [];
  }

  function scheduleDelayedChanges(delayedChanges) {
    delayedChanges.forEach((change) => {
      const timerId = setTimeout(() => {
        Object.assign(tweenTo, change.state);
        startTween(change.durationMs || DEFAULT_TWEEN_DURATION_MS);
      }, change.delayMs);
      delayedTimers.push(timerId);
    });
  }

  function goToBeat(rawIndex) {
    const clampedIndex = Math.max(0, Math.min(beats.length - 1, rawIndex));
    if (clampedIndex === currentBeat) {
      return;
    }
    currentBeat = clampedIndex;
    clearDelayedTimers();

    const beat = beats[clampedIndex];
    tweenTo = createBeatTarget(beat);
    startTween(beat.durationMs || DEFAULT_TWEEN_DURATION_MS);

    onBeatChange(beat, clampedIndex, () => currentBeat === clampedIndex);
    scheduleDelayedChanges(beat.delayed || []);
  }

  function nextBeat() {
    goToBeat(currentBeat + 1);
  }

  function previousBeat() {
    goToBeat(currentBeat - 1);
  }

  /**
   * Advances all tween channels for the given animation frame timestamp.
   *
   * @param {number} now
   * @returns {typeof DEFAULT_STATE}
   */
  function advance(now) {
    const progress = Math.min(1, (now - tweenStart) / tweenDuration);
    const eased = easeInOutCubic(progress);
    for (const key in tweenTo) {
      state[key] = lerp(tweenFrom[key], tweenTo[key], eased);
    }
    return state;
  }

  return {
    goToBeat,
    nextBeat,
    previousBeat,
    advance,
    getState: () => state,
    getCurrentBeat: () => currentBeat,
  };
}
