/**
 * Tracks reduced-motion state from `prefers-reduced-motion: reduce` and allows
 * runtime toggling (keyboard `M`), mirroring state onto `body.reduced-motion`.
 *
 * @param {{ onChange?: (reduced: boolean) => void }} [options]
 */
export function createMotionPreference({ onChange } = {}) {
  const mediaQuery =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)')
      : null;

  let manualOverride = null;

  function isReduced() {
    if (manualOverride !== null) {
      return manualOverride;
    }
    return Boolean(mediaQuery && mediaQuery.matches);
  }

  function syncBodyClass() {
    document.body.classList.toggle('reduced-motion', isReduced());
  }

  function notify() {
    syncBodyClass();
    if (onChange) {
      onChange(isReduced());
    }
  }

  if (mediaQuery && typeof mediaQuery.addEventListener === 'function') {
    mediaQuery.addEventListener('change', () => {
      if (manualOverride === null) {
        notify();
      }
    });
  }

  syncBodyClass();

  function toggle() {
    manualOverride = !isReduced();
    notify();
    return manualOverride;
  }

  return { isReduced, toggle };
}
