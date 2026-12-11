import { CURSOR_IDLE_MS } from './constants.js';

const IGNORED_CLICK_SELECTOR = '#grid,#notes,#help,#fallback-nav';

/**
 * Binds presentation click navigation, keyboard shortcuts, and idle-cursor hiding.
 */
export function bindInput({
  onNext,
  onPrevious,
  onToggleNotes,
  onToggleGrid,
  onToggleHelp,
  onToggleMotion,
  onCloseOverlays,
  idleDelayMs = CURSOR_IDLE_MS,
}) {
  const keyActions = {
    ArrowRight: (event) => {
      event.preventDefault();
      onNext();
    },
    ' ': (event) => {
      event.preventDefault();
      onNext();
    },
    ArrowLeft: () => onPrevious(),
    n: () => onToggleNotes(),
    N: () => onToggleNotes(),
    g: () => onToggleGrid(),
    G: () => onToggleGrid(),
    m: () => onToggleMotion && onToggleMotion(),
    M: () => onToggleMotion && onToggleMotion(),
    '?': () => onToggleHelp(),
    Escape: () => onCloseOverlays(),
  };

  window.addEventListener('click', (event) => {
    if (!event.target.closest(IGNORED_CLICK_SELECTOR)) {
      onNext();
    }
  });

  window.addEventListener('keydown', (event) => {
    const action = keyActions[event.key];
    if (action) {
      action(event);
    }
  });

  let idleTimer;
  function wakeCursor() {
    document.body.classList.remove('idle');
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => document.body.classList.add('idle'), idleDelayMs);
  }

  window.addEventListener('mousemove', wakeCursor);
  wakeCursor();
}
