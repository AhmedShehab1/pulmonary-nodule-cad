const MIN_SCALE = 0.55;
const SMOOTH = 21; // ms per frame that still looks smooth
const PROBE_FRAMES = 7;

const median = (values) => [...values].sort((a, b) => a - b)[values.length >> 1];

/**
 * Lowers the resolution when frames stay slow, so weaker machines still move smoothly. Before it
 * does, it leaves a few frames undrawn to time the display alone: a 30 Hz projector or a laptop
 * saving power is not a slow computer, and a blurry picture would not make it faster.
 */
export function createQuality(onChange) {
  let scale = 1;
  let slow = 0;
  let limit = SMOOTH;
  let probe = null;

  function decide() {
    const allowed = median(probe) * 1.25;
    probe = null;
    slow = 0;
    if (allowed > limit) {
      limit = allowed;
    } else {
      scale = Math.max(MIN_SCALE, scale * 0.86);
      onChange();
    }
  }

  function drawn(ms) {
    slow = ms > limit ? slow + 1 : Math.max(0, slow - 0.5);
    if (slow > 24 && scale > MIN_SCALE) {
      probe = [];
    }
  }

  return {
    scale: () => scale,
    /** Takes the time since the last frame; answers whether the next picture should be drawn. */
    watch(ms) {
      if (!probe) {
        drawn(ms);
      } else if (probe.push(ms) === PROBE_FRAMES) {
        decide();
      }
      return !probe;
    },
  };
}
