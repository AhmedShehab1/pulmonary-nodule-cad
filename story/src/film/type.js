const STAGGER_MS = 55;

function words(text) {
  return text
    .split(' ')
    .map((word, i) => `<span class="w"><span style="transition-delay:${i * STAGGER_MS}ms">${word}</span></span>`)
    .join(' ');
}

/** Keeps a pinned label on narrow screens. Rings stay exactly on their point. */
function clampToScreen({ x, world, kind = '' }, width) {
  const label = world && !kind.includes('ring');
  return label ? Math.min(x, 1 - (width + 12) / window.innerWidth) : x;
}

/**
 * The few words on screen. Titles rise out of a mask word by word; tags are pinned to points
 * in the 3D scene.
 */
export function createType(root) {
  const title = Object.assign(document.createElement('h1'), { className: 'film-title' });
  const caption = Object.assign(document.createElement('p'), { className: 'film-caption' });
  const block = Object.assign(document.createElement('div'), { className: 'film-text' });
  const layer = Object.assign(document.createElement('div'), { className: 'film-tags' });
  block.append(title, caption);
  root.append(layer, block);
  let shown = { title: null, caption: null };
  let timer = null;
  const tags = [];

  function write(beat) {
    block.className = `film-text at-${beat.at || 'bottom'} ${beat.tone === 'dark' ? 'dark' : ''} ${beat.shade ? 'shade' : ''} ${beat.size || ''}`;
    title.innerHTML = words(beat.title || '');
    caption.innerHTML = beat.caption || '';
    shown = { title: beat.title, caption: beat.caption };
    void block.offsetWidth; // start the transition from the hidden state
    block.classList.add('on');
  }

  /** Labels of the moment that ends fade out where they stood. */
  function releaseTags() {
    tags.filter((tag) => Number(tag.style.opacity) > 0.02).forEach((tag) => {
      const ghost = tag.cloneNode(true);
      ghost.classList.add('ghost');
      ghost.addEventListener('animationend', () => ghost.remove());
      layer.append(ghost);
      tag.style.opacity = 0;
    });
  }

  /** Swaps the words. Text that stays the same is left alone. */
  function show(beat, { delay = 350, instant = false } = {}) {
    clearTimeout(timer);
    if (!instant) {
      releaseTags();
    }
    const same = beat.title === shown.title && beat.caption === shown.caption;
    if (same) {
      block.classList.add('on'); // it may have been leaving already
      return;
    }
    if (instant) {
      write(beat);
      block.classList.add('instant');
      return;
    }
    block.classList.remove('on', 'instant');
    timer = setTimeout(() => write(beat), delay + (beat.wait || 0) * 1000);
  }

  function tagAt(i) {
    if (!tags[i]) {
      tags[i] = Object.assign(document.createElement('div'), { className: 'tag' });
      layer.append(tags[i]);
    }
    return tags[i];
  }

  /** `list` items: `{ text, x, y, alpha, kind }` with x and y as shares of the window. */
  function pin(list) {
    list.forEach((item, i) => {
      const tag = tagAt(i);
      tag.className = `tag ${item.kind || ''}`;
      if (tag.dataset.text !== item.text) {
        tag.innerHTML = item.text;
        tag.dataset.text = item.text;
        tag.dataset.width = tag.scrollWidth;
      }
      tag.style.opacity = item.behind ? 0 : item.alpha;
      tag.style.transform = `translate(${(clampToScreen(item, Number(tag.dataset.width)) * 100).toFixed(3)}vw, ${(item.y * 100).toFixed(3)}vh)`;
    });
    tags.slice(list.length).forEach((tag) => { tag.style.opacity = 0; });
  }

  return { show, pin };
}
