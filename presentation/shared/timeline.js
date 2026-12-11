import {
  DEFAULT_LOOK_AT,
  DEFAULT_TWEEN_DURATION_MS,
  REDUCED_DELAY_MAX_MS,
  REDUCED_TWEEN_DURATION_MS,
} from './constants.js';
import { easeInOutCubic, lerp } from './math.js';

/**
 * Resolves a beat's partial state overrides and camera vectors into a complete
 * target state matching all keys of `defaultState`.
 *
 * @param {object} beat
 * @param {Record<string, number>} defaultState
 * @param {readonly [number, number, number]} [defaultLookAt=DEFAULT_LOOK_AT]
 */
export function createBeatTarget(beat, defaultState, defaultLookAt = DEFAULT_LOOK_AT) {
  const { state: overrides, camera: position, lookAt = defaultLookAt } = beat;
  const target = { ...defaultState, ...overrides };
  [target.camX, target.camY, target.camZ] = position;
  [target.lookX, target.lookY, target.lookZ] = lookAt;
  return target;
}

/**
 * Owns beat navigation, cubic state tweening, and per-beat delayed transitions.
 */
export function createTimeline({
  beats,
  defaultState,
  defaultLookAt = DEFAULT_LOOK_AT,
  defaultDurationMs = DEFAULT_TWEEN_DURATION_MS,
  isReducedMotion = () => false,
  onBeatChange,
}) {
  const state = { ...defaultState };
  let tweenFrom = { ...defaultState };
  let tweenTo = { ...defaultState };
  let tweenStart = 0;
  let tweenDuration = defaultDurationMs;
  let currentBeat = -1;
  let delayedTimers = [];

  function resolveDuration(durationMs) {
    const base = durationMs || defaultDurationMs;
    return isReducedMotion() ? Math.min(base, REDUCED_TWEEN_DURATION_MS) : base;
  }

  function resolveDelay(delayMs) {
    return isReducedMotion() ? Math.min(delayMs, REDUCED_DELAY_MAX_MS) : delayMs;
  }

  function startTween(durationMs) {
    tweenFrom = { ...state };
    tweenStart = performance.now();
    tweenDuration = Math.max(1, resolveDuration(durationMs));
  }

  function clearDelayedTimers() {
    delayedTimers.forEach(clearTimeout);
    delayedTimers = [];
  }

  function scheduleDelayedChanges(delayedChanges) {
    delayedChanges.forEach((change) => {
      const timerId = setTimeout(() => {
        Object.assign(tweenTo, change.state);
        startTween(change.durationMs || defaultDurationMs);
      }, resolveDelay(change.delayMs));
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
    tweenTo = createBeatTarget(beat, defaultState, defaultLookAt);
    startTween(beat.durationMs || defaultDurationMs);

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
   * @returns {Record<string, number>}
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
