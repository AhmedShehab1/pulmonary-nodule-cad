import { TEXT_SWAP_DELAY_MS, TOAST_FADE_MS } from './constants.js';

function byId(elementId) {
  return document.getElementById(elementId);
}

function formatBeatNumber(beatNumber) {
  return String(beatNumber).padStart(2, '0');
}

/**
 * Controls the HTML typography scrim, speaker-notes drawer, overview grid,
 * keyboard help modal, and initial hint toast.
 */
export function createOverlay({
  beats,
  onSelectBeat,
  textSwapDelayMs = TEXT_SWAP_DELAY_MS,
  toastFadeMs = TOAST_FADE_MS,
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

  overviewGrid.innerHTML = beats
    .map(
      (beat, beatIndex) =>
        `<button data-index="${beatIndex}"><i>${formatBeatNumber(beatIndex + 1)}</i>${beat.shortTitle}</button>`,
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
    textContainer.style.opacity = 0;
    setTimeout(() => {
      if (!isStillCurrent()) {
        return;
      }
      headlineElement.innerHTML = beat.headline;
      subtitleElement.innerHTML = beat.subtitle;
      metricElement.innerHTML = beat.metric;
      footnoteElement.textContent = beat.footnote || '';
      notesBodyElement.innerHTML = beat.notes;
      counterElement.textContent = `${formatBeatNumber(beatIndex + 1)} / ${formatBeatNumber(beats.length)} · ${beat.shortTitle}`;
      textContainer.style.opacity = 1;
    }, textSwapDelayMs);
  }

  function scheduleToastFade(delayMs = toastFadeMs) {
    setTimeout(() => {
      toastElement.style.opacity = 0;
    }, delayMs);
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
  };
}
