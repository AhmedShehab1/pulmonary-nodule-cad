function formatBeatNumber(beatNumber) {
  return String(beatNumber).padStart(2, '0');
}

function resolveFallbackImageSrc(beatNum, fallbackBasePath) {
  const embedded = window.__EMBEDDED_FALLBACK_IMAGES__;
  if (embedded && typeof embedded[beatNum] === 'string') {
    return embedded[beatNum];
  }
  return `${fallbackBasePath}/beat-${beatNum}.png`;
}

function buildFallbackMarkup() {
  return `
    <img id="fallback-img" alt="">
    <nav id="fallback-nav" aria-label="Beat navigation">
      <span class="fallback-badge">Static view · WebGL unavailable</span>
      <button type="button" data-action="prev" aria-label="Previous beat">← Prev</button>
      <span id="fallback-counter" aria-live="polite"></span>
      <button type="button" data-action="next" aria-label="Next beat">Next →</button>
    </nav>
  `;
}

function hasWebGLSupport() {
  try {
    const probe = document.createElement('canvas');
    return Boolean(
      probe.getContext('webgl2') ||
        probe.getContext('webgl') ||
        probe.getContext('experimental-webgl'),
    );
  } catch {
    return false;
  }
}

/**
 * Attempts to initialize a WebGL stage, returning `null` if context creation fails.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {(canvas: HTMLCanvasElement) => object} createStageFn
 */
export function tryCreateStage(canvas, createStageFn) {
  if (!hasWebGLSupport()) {
    return null;
  }
  try {
    return createStageFn(canvas);
  } catch {
    return null;
  }
}

/**
 * Activates the static PNG fallback view when WebGL is unavailable while keeping
 * headline/subtitle/metric overlays, speaker notes, overview grid, and prev/next
 * navigation fully functional.
 */
export function activateStaticFallback({
  beats,
  initialBeatIndex = 0,
  fallbackBasePath = './fallback',
  overlay,
  onToggleMotion,
  bindInputFn,
}) {
  const stageCanvas = document.getElementById('stage');
  const fallbackRoot = document.getElementById('fallback');
  if (stageCanvas) {
    stageCanvas.hidden = true;
  }
  document.body.classList.add('static-fallback');
  fallbackRoot.hidden = false;
  fallbackRoot.innerHTML = buildFallbackMarkup();

  const imageElement = document.getElementById('fallback-img');
  const counterElement = document.getElementById('fallback-counter');
  const prevButton = fallbackRoot.querySelector('button[data-action="prev"]');
  const nextButton = fallbackRoot.querySelector('button[data-action="next"]');

  imageElement.addEventListener('error', () => {
    imageElement.classList.add('missing');
  });

  let currentBeat = -1;

  function goToBeat(rawIndex) {
    const clampedIndex = Math.max(0, Math.min(beats.length - 1, rawIndex));
    if (clampedIndex === currentBeat) {
      return;
    }
    currentBeat = clampedIndex;
    const beat = beats[clampedIndex];
    const beatNum = formatBeatNumber(clampedIndex + 1);

    imageElement.classList.remove('missing');
    imageElement.src = resolveFallbackImageSrc(beatNum, fallbackBasePath);
    imageElement.alt = `${beat.shortTitle}: ${beat.headline}`;

    counterElement.textContent = `${beatNum} / ${formatBeatNumber(beats.length)}`;
    prevButton.disabled = clampedIndex === 0;
    nextButton.disabled = clampedIndex === beats.length - 1;

    overlay.showBeat(beat, clampedIndex, () => currentBeat === clampedIndex);
  }

  const nextBeat = () => goToBeat(currentBeat + 1);
  const previousBeat = () => goToBeat(currentBeat - 1);

  prevButton.addEventListener('click', previousBeat);
  nextButton.addEventListener('click', nextBeat);

  bindInputFn({
    onNext: nextBeat,
    onPrevious: previousBeat,
    onToggleNotes: overlay.toggleNotes,
    onToggleGrid: overlay.toggleGrid,
    onToggleHelp: overlay.toggleHelp,
    onToggleMotion,
    onCloseOverlays: overlay.closeOverlays,
  });

  goToBeat(initialBeatIndex);
  return { goToBeat, nextBeat, previousBeat };
}
