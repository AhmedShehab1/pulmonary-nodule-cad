import {
  REDUCED_TEXT_SWAP_DELAY_MS,
  TEXT_SWAP_DELAY_MS,
  TOAST_FADE_MS,
} from './constants.js';

function byId(elementId) {
  return document.getElementById(elementId);
}

function formatBeatNumber(beatNumber) {
  return String(beatNumber).padStart(2, '0');
}

/**
 * Controls the HTML typography scrim, speaker-notes drawer, overview grid,
 * keyboard help modal, and status/hint toast.
 */
export function createOverlay({
  beats,
  onSelectBeat,
  textSwapDelayMs = TEXT_SWAP_DELAY_MS,
  toastFadeMs = TOAST_FADE_MS,
  isReducedMotion = () => false,
}) {
  const textContainer = byId('txt');
  const headlineElement = byId('h');
  const subtitleElement = byId('s');
  const metricElement = byId('m');
  const footnoteElement = byId('f');
  const counterElement = byId('ct');
  const notesBodyElement = byId('nt');
  const notesPanel = byId('notes');
  const overviewGrid = byId('grid');
  const helpOverlay = byId('help');
  const toastElement = byId('toast');

  let toastTimer = null;

  overviewGrid.innerHTML = beats
    .map(
      (beat, beatIndex) =>
        `<button type="button" data-index="${beatIndex}"><i>${formatBeatNumber(beatIndex + 1)}</i>${beat.shortTitle}</button>`,
    )
    .join('');

  overviewGrid.onclick = (event) => {
    const button = event.target.closest('button');
    if (button) {
      onSelectBeat(Number(button.dataset.index));
      overviewGrid.classList.remove('on');
    }
  };

  function showBeat(beat, beatIndex, isStillCurrent) {
    const delayMs = isReducedMotion()
      ? Math.min(textSwapDelayMs, REDUCED_TEXT_SWAP_DELAY_MS)
      : textSwapDelayMs;
    textContainer.style.opacity = 0;
    setTimeout(() => {
      if (!isStillCurrent()) {
        return;
      }
      headlineElement.innerHTML = beat.headline;
      subtitleElement.innerHTML = beat.subtitle;
      metricElement.innerHTML = beat.metric;
      metricElement.classList.toggle('data-missing', Boolean(beat.dataMissing));
      footnoteElement.textContent = beat.footnote || '';
      notesBodyElement.innerHTML = beat.notes;
      counterElement.textContent = `${formatBeatNumber(beatIndex + 1)} / ${formatBeatNumber(beats.length)} · ${beat.shortTitle}`;
      textContainer.style.opacity = 1;
    }, delayMs);
  }

  function scheduleToastFade(delayMs = toastFadeMs) {
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastElement.style.opacity = 0;
    }, delayMs);
  }

  function showToastMessage(message, durationMs = 2400) {
    toastElement.textContent = message;
    toastElement.style.opacity = 1;
    scheduleToastFade(durationMs);
  }

  return {
    showBeat,
    toggleNotes: () => notesPanel.classList.toggle('on'),
    toggleGrid: () => overviewGrid.classList.toggle('on'),
    toggleHelp: () => helpOverlay.classList.toggle('on'),
    closeOverlays: () => {
      overviewGrid.classList.remove('on');
      helpOverlay.classList.remove('on');
    },
    scheduleToastFade,
    showToastMessage,
  };
}
